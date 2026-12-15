"""
Sabha AI — Complete 7-Step Orchestrated Meeting Intelligence Pipeline (v2.5.0-GOV)

ARCHITECTURE CONTRACT (Permanent):
    Layer 1  — original_audio         (NEVER overwritten)
    Layer 2  — raw_asr_segments       (Faster-Whisper ONLY, IMMUTABLE)
    Layer 3  — vad_segments           (silence/noise gate results)
    Layer 4  — diarized_segments      (speaker assignments, NO text modification)
    Layer 5  — canonical_speaker_transcript  (ASR text + speaker label)
    Layer 6  — qwen3_analysis         (semantic intelligence — NEVER modifies Layer 5)

Qwen3 MUST NEVER appear in Layer 1-5.
Diarization MUST NEVER modify raw_text.
Silent ASR fallback is PERMANENTLY PROHIBITED.
Every run creates a ProcessingRun record (Point 19).
Every ASR run creates an AsrRunAudit record (Point 24).
Every audio file passes an AudioQualityReport check (Point 9).
"""

import gc
import os
import time
import uuid
import json
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, Recording, Transcript, TranscriptSegment,
    Speaker, SpeakerSegment, SpeakerTranscript, Topic,
    Decision, ActionItem, Deadline, AiInsight, AiSource,
    MeetingMinutes, ProcessingJob, AuditLog, SegmentDataLineage,
    QwenRetryAttempt, ProcessingRun, AudioQualityReport, AsrRunAudit
)
from app.services.speech_to_text import speech_to_text_service
from app.services.speaker_diarizer import speaker_diarizer_service
from app.services.transcript_aligner import transcript_aligner_service
from app.services.transcript_enhancer import transcript_enhancer_service
from app.services.audio_quality_gate import audio_quality_gate
from app.services.local_llm import local_llm_service, QwenUnavailableException, ModelMismatchException
from app.core.security import SecurityManager
from app.core.audit import AuditService
from app.config import TRANSCRIPT_ENHANCER_USE_LLM, AUTO_TRANSLATE_TRANSCRIPT, LOW_MEMORY_MACHINE


def _meeting_local_date(meeting) -> Optional[datetime]:
    """Meeting timestamps are stored in UTC; deadlines like 'Friday' are relative to the local day."""
    stamp = getattr(meeting, "scheduled_date", None) or getattr(meeting, "created_at", None)
    if not stamp:
        return None
    try:
        return stamp.replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
    except Exception:
        return stamp


def _free_memory_for_asr():
    """
    Counterpart of _free_memory_for_llm: before speech recognition starts, ask Ollama to release
    the LLM when free RAM is short, so Whisper and speaker detection do not run from the page file.
    """
    try:
        import psutil
        if psutil.virtual_memory().available >= 5 * 1024 ** 3:
            return
        if local_llm_service.unload_model():
            print("[Pipeline] Low free RAM: asked Ollama to release the LLM before speech recognition.")
    except Exception as e:
        print(f"[Pipeline] LLM release skipped: {e}")


def _free_memory_for_llm():
    """
    On machines with little free RAM the cached Whisper model and the LLM cannot both stay in
    memory: the LLM then runs from the page file and a 5 minute job takes an hour.
    Speech recognition is already finished at this point, so its model is released
    (it reloads from disk in a few seconds for the next meeting).
    """
    try:
        import psutil
        if psutil.virtual_memory().available >= 5 * 1024 ** 3:
            return
        cached = getattr(speech_to_text_service, "_cached_models", None)
        if cached:
            cached.clear()
            gc.collect()
            print("[Pipeline] Low free RAM: released the cached Whisper model before LLM analysis.")
    except Exception as e:
        print(f"[Pipeline] Memory release skipped: {e}")

def _release_llm_after_use():
    """
    Small machines (8 GB): once the last AI step is finished, ask Ollama to give the ~3 GB of
    model memory back instead of holding it for the usual 15 minutes. It reloads on demand.
    """
    if not LOW_MEMORY_MACHINE:
        return
    try:
        if local_llm_service.unload_model():
            print("[Pipeline] AI steps finished: released the local model from RAM.")
    except Exception as e:
        print(f"[Pipeline] Model release skipped: {e}")


PIPELINE_STEPS = [
    (1, "Saving recording"),
    (2, "Preparing audio"),
    (3, "Generating transcript"),
    (4, "Detecting speakers"),
    (5, "Aligning transcript"),
    (6, "Generating AI insights"),
    (7, "Saving results")
]

class MeetingPipeline:
    def _update_job_status(
        self,
        db: Session,
        meeting_id: str,
        step: int,
        step_name: str,
        progress: float,
        status: str = "RUNNING",
        error: Optional[str] = None,
        error_message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None
    ):
        """Update atomic job progress on database for the UI processing screen"""
        err_val = error_message if error_message is not None else error
        job = db.query(ProcessingJob).filter(ProcessingJob.meeting_id == meeting_id).first()
        if not job:
            job = ProcessingJob(
                id=str(uuid.uuid4()),
                meeting_id=meeting_id,
                current_step=step,
                step_name=step_name,
                progress_percent=progress,
                status=status,
                started_at=datetime.utcnow()
            )
            db.add(job)
        else:
            job.current_step = step
            job.step_name = step_name
            job.progress_percent = progress
            job.status = status
            if err_val:
                job.error_message = err_val
            if details:
                job.step_details_json = json.dumps(details)
            if status in ("COMPLETED", "FAILED"):
                job.completed_at = datetime.utcnow()

        db.commit()

    def _ai_progress_reporter(self, db: Session, meeting_id: str, label: str):
        """
        Callback for generate_intelligence. A CPU-only laptop needs minutes for this step, so the
        progress bar keeps moving (85 -> 98 %) and the processing screen says what the model is
        doing instead of looking frozen.
        """
        state = {"at": 0.0}
        stage_text = {
            "reading": "reading the transcript",
            "writing": "writing the minutes",
            "summary": "writing the overall summary"
        }

        def _report(p: Dict[str, Any]) -> None:
            now = time.time()
            if now - state["at"] < 8.0:
                return
            state["at"] = now
            parts = int(p.get("parts") or 1)
            note = stage_text.get(p.get("stage"), "working")
            if parts > 1 and p.get("stage") != "summary":
                note = f"part {p.get('part')} of {parts}: {note}"
            try:
                self._update_job_status(
                    db, meeting_id, 6, label,
                    round(85.0 + 13.0 * float(p.get("fraction") or 0.0), 1),
                    details={"note": note}
                )
            except Exception:
                db.rollback()

        return _report

    def run_pipeline(
        self,
        meeting_id: str,
        audio_path: Path,
        model_profile: str = "BALANCED",
        language: Optional[str] = None,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Execute the 7-step pipeline with fault isolation.
        Preserves each layer incrementally in the database.
        """
        db = SessionLocal()
        start_overall = time.time()
        processing_run_id = str(uuid.uuid4())

        try:
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            if not meeting:
                raise ValueError(f"Meeting {meeting_id} does not exist.")

            # --- Create ProcessingRun record (Point 19) ---
            # Every pipeline execution gets its own run_id.
            # Reprocessing creates a NEW row — previous runs remain auditable.
            prev_run_count = db.query(ProcessingRun).filter(
                ProcessingRun.meeting_id == meeting_id
            ).count()
            from app.config import MODEL_PROFILES, PRODUCTION_ASR_PROFILE
            _profile_key = model_profile.upper() if model_profile.upper() in MODEL_PROFILES else PRODUCTION_ASR_PROFILE
            proc_run = ProcessingRun(
                id=processing_run_id,
                meeting_id=meeting_id,
                run_number=prev_run_count + 1,
                trigger="INITIAL" if prev_run_count == 0 else "REPROCESS",
                whisper_model=MODEL_PROFILES[_profile_key]["whisper_model"],
                whisper_profile=_profile_key,
                language_mode=language if language else "auto",
                status="RUNNING",
                started_at=datetime.utcnow(),
                app_version="2.5.0-GOV"
            )
            db.add(proc_run)
            db.commit()

            meeting.status = "PROCESSING"
            db.commit()

            AuditService.log_event(
                db,
                event_type="PIPELINE_STARTED",
                description=(
                    f"Pipeline run #{proc_run.run_number} started for meeting '{meeting.title}' "
                    f"(Profile: {model_profile}, run_id={processing_run_id[:8]})."
                ),
                meeting_id=meeting_id,
                metadata={"processing_run_id": processing_run_id, "run_number": proc_run.run_number}
            )

            # ------------------------------------------------------------------
            # STEP 1: Saving recording (Validation & File existence)
            # ------------------------------------------------------------------
            self._update_job_status(db, meeting_id, 1, "Saving recording", 14.0)
            if not audio_path.exists():
                raise FileNotFoundError(f"Recording file missing: {audio_path}")
            file_size = audio_path.stat().st_size
            time.sleep(0.3)  # brief state transition

            # ------------------------------------------------------------------
            # STEP 2: Preparing audio (Forensic checksums & Audio validation)
            # ------------------------------------------------------------------
            self._update_job_status(db, meeting_id, 2, "Preparing audio (Quality Gate + Checksums)", 28.0)
            sha256_hash = SecurityManager.calculate_file_sha256(audio_path)

            import soundfile as sf
            try:
                audio_info = sf.info(str(audio_path))
                actual_duration = round(audio_info.duration, 2)
                meeting.duration_seconds = actual_duration
            except Exception:
                actual_duration = meeting.duration_seconds

            # --- Audio Quality Gate (Point 9) ---
            # Run BEFORE ASR. If audio has no usable speech energy, do not run ASR.
            # This prevents silence/fan noise from producing hallucinated text.
            quality_report = audio_quality_gate.inspect(
                audio_path=audio_path,
                meeting_id=meeting_id,
                processing_run_id=processing_run_id
            )
            audio_quality_gate.persist_report(db, quality_report)

            # Store microphone device info on ProcessingRun
            mic_device = getattr(meeting, "recording_device", None)
            proc_run.audio_duration_seconds = actual_duration
            proc_run.audio_sha256 = sha256_hash
            proc_run.microphone_device = mic_device
            db.commit()

            if not quality_report["quality_pass"]:
                flags = quality_report.get("quality_flags", [])
                flags_str = "; ".join(flags)
                AuditService.log_event(
                    db,
                    event_type="AUDIO_QUALITY_FAIL",
                    description=(
                        f"Audio quality gate FAILED for meeting {meeting_id[:8]}: {flags_str}. "
                        f"ASR aborted to prevent hallucination. Original audio is preserved."
                    ),
                    meeting_id=meeting_id,
                    metadata={"quality_flags": flags, "rms": quality_report.get("rms_level"),
                              "processing_run_id": processing_run_id}
                )
                raise ValueError(
                    f"[AudioQualityGate] Audio quality too poor to transcribe: {flags_str}. "
                    f"Original audio is preserved intact at {audio_path}."
                )

            # Upsert Layer 1 Recording metadata
            rec = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
            if not rec:
                rec = Recording(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    file_path=str(audio_path),
                    file_size_bytes=file_size,
                    sha256_hash=sha256_hash,
                    duration_seconds=actual_duration
                )
                db.add(rec)
            else:
                rec.sha256_hash = sha256_hash
                rec.file_size_bytes = file_size
                rec.duration_seconds = actual_duration
            db.commit()

            # ------------------------------------------------------------------
            # STEP 3: Generating transcript (Faster-Whisper Layer 2)
            # ------------------------------------------------------------------
            self._update_job_status(db, meeting_id, 3, "Generating transcript (Faster-Whisper)", 42.0)
            # Not while another meeting is being translated: that job is using the model right now
            if not self._translations_running:
                _free_memory_for_asr()
            AuditService.log_event(
                db,
                event_type="TRANSCRIPTION_STARTED",
                description=f"Faster-Whisper ASR starting (Profile: {model_profile}, run_id={processing_run_id[:8]}).",
                meeting_id=meeting_id
            )
            target_language = language
            if language and language.lower() in ("auto", "bilingual", "hinglish", "none", ""):
                target_language = None

            # Pass full audit context to ASR — every transcription is traceable (Point 24)
            stt_result = speech_to_text_service.transcribe(
                audio_path=audio_path,
                profile=model_profile,
                language=target_language,
                meeting_id=meeting_id,
                processing_run_id=processing_run_id,
                microphone_device=mic_device,
                audio_sha256=sha256_hash,
            )

            # Update ProcessingRun with ASR results
            proc_run.detected_language = stt_result.get("detected_language")
            proc_run.language_probability = stt_result.get("language_probability")
            proc_run.asr_segment_count = len(stt_result.get("segments", []))
            proc_run.silence_rejected_count = stt_result.get("silence_rejected_count", 0)
            proc_run.inaudible_count = stt_result.get("inaudible_count", 0)
            db.commit()

            # Persist Layer 2 (Raw Transcript)
            transcript_record = db.query(Transcript).filter(Transcript.meeting_id == meeting_id).first()
            if not transcript_record:
                transcript_record = Transcript(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    raw_text=stt_result["raw_text"],
                    detected_language=stt_result["detected_language"],
                    model_name=stt_result["model_name"],
                    model_version=stt_result["model_version"],
                    is_raw=True
                )
                db.add(transcript_record)
                db.flush()

            # Clear any previous segments and lineage if re-running
            db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == meeting_id).delete()
            db.query(SegmentDataLineage).filter(SegmentDataLineage.meeting_id == meeting_id).delete()

            persisted_segments = []
            for seg in stt_result["segments"]:
                t_seg = TranscriptSegment(
                    id=str(uuid.uuid4()),
                    transcript_id=transcript_record.id,
                    meeting_id=meeting_id,
                    segment_index=seg["segment_index"],
                    start_time=seg["start"],
                    end_time=seg["end"],
                    text=seg["text"],
                    confidence=seg["confidence"],
                    words_json=json.dumps(seg.get("words", []))
                )
                db.add(t_seg)
                persisted_segments.append(t_seg)

                # Requirement 30: Data Lineage tracking
                lineage = SegmentDataLineage(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    segment_id=t_seg.id,
                    audio_start=t_seg.start_time,
                    audio_end=t_seg.end_time,
                    speaker_cluster_id=None,
                    raw_whisper_text=t_seg.text,
                    normalized_text=None,
                    display_text=t_seg.text,
                    qwen3_generated_text=None,
                    processing_stage="RAW_WHISPER",
                    explanation="Raw Faster-Whisper immutable speech recognition segment"
                )
                db.add(lineage)
            db.commit()

            AuditService.log_event(
                db,
                event_type="TRANSCRIPTION_COMPLETED",
                description=f"Faster-Whisper generated {len(persisted_segments)} raw segments. Detected language: {stt_result['detected_language']}.",
                meeting_id=meeting_id
            )

            # ------------------------------------------------------------------
            # STEP 4: Detecting speakers (Pyannote / Diarization Layer 3)
            # ------------------------------------------------------------------
            self._update_job_status(db, meeting_id, 4, "Detecting speakers (Pyannote Diarization)", 57.0)
            AuditService.log_event(
                db,
                event_type="DIARIZATION_STARTED",
                description="Beginning Pyannote / ECAPA-TDNN acoustic speaker segmentation.",
                meeting_id=meeting_id
            )
            raw_segments_dicts = [
                {"id": s.id, "start": s.start_time, "end": s.end_time, "text": s.text, "words_json": s.words_json}
                for s in persisted_segments
            ]
            diar_segments = speaker_diarizer_service.diarize(
                audio_path=audio_path,
                known_transcript_segments=raw_segments_dicts,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers
            )

            # Persist Layer 3 (Speakers & Diarization Segments)
            # Clean old speaker entities for this meeting (respecting foreign key order)
            db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).delete()
            db.query(SpeakerSegment).filter(SpeakerSegment.meeting_id == meeting_id).delete()
            db.query(Speaker).filter(Speaker.meeting_id == meeting_id).delete()
            db.commit()

            # Unique speakers map (sorted numerically: Speaker 1, Speaker 2, ..., Speaker 10)
            speaker_labels = sorted(
                list(set(d["speaker_label"] for d in diar_segments)),
                key=lambda lbl: (int(lbl.split()[-1]) if lbl.split()[-1].isdigit() else 9999, lbl),
            )
            speaker_entity_map = {}

            for label in speaker_labels:
                seg_match = next((d for d in diar_segments if d.get("speaker_label") == label), None)
                cluster_id = (seg_match.get("speaker_cluster_id") if seg_match else None) or f"{meeting_id[:8]}_{label.replace(' ', '_').lower()}"
                spk = Speaker(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    speaker_label=label,
                    display_name=label,
                    speaker_cluster_id=cluster_id,
                    confidence=1.0,
                    verification_status="DIARIZED"
                )
                db.add(spk)
                db.flush()
                speaker_entity_map[label] = spk

            for d in diar_segments:
                spk_obj = speaker_entity_map.get(d["speaker_label"])
                if spk_obj:
                    spk_seg = SpeakerSegment(
                        id=str(uuid.uuid4()),
                        meeting_id=meeting_id,
                        speaker_id=spk_obj.id,
                        start_time=d["start"],
                        end_time=d["end"],
                        confidence=d.get("confidence", 1.0)
                    )
                    db.add(spk_seg)
            db.commit()

            AuditService.log_event(
                db,
                event_type="DIARIZATION_COMPLETED",
                description=f"Diarization identified {len(speaker_labels)} distinct speaker(s): {', '.join(speaker_labels)}.",
                meeting_id=meeting_id
            )

            # ------------------------------------------------------------------
            # STEP 5: Aligning transcript & Contextual Transcript Enhancement (Permanent Architecture)
            # Original Audio -> Raw Whisper Transcript -> Speaker Diarization -> Contextual Enhanced Transcript -> Qwen3 Intelligence
            # ------------------------------------------------------------------
            self._update_job_status(db, meeting_id, 5, "Aligning transcript and speakers", 71.0)
            aligned_turns = transcript_aligner_service.align(
                transcript_segments=raw_segments_dicts,
                diarization_segments=diar_segments
            )

            # Contextual Transcript Enhancement (Phonetic & Semantic Correction with Zero Hallucination)
            AuditService.log_event(
                db,
                event_type="ENHANCEMENT_STARTED",
                description="Beginning contextual phonetic enhancement on speaker-aligned turns (Hindi/English/Hinglish).",
                meeting_id=meeting_id
            )
            enhancement_result = transcript_enhancer_service.enhance_speaker_turns(
                speaker_turns=aligned_turns,
                meeting_title=meeting.title or "",
                language=stt_result.get("detected_language"),
                use_llm=TRANSCRIPT_ENHANCER_USE_LLM
            )
            enhanced_turns = enhancement_result["enhanced_turns"]

            # Persist Layer 2 update: full enhanced text on Transcript (raw_text remains 100% immutable audit evidence)
            transcript_record.enhanced_text = enhancement_result["full_enhanced_text"]
            db.flush()

            # Clear old aligned transcripts
            db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).delete()

            for turn in enhanced_turns:
                spk_obj = speaker_entity_map.get(turn["speaker_label"])
                spk_id = spk_obj.id if spk_obj else speaker_entity_map[speaker_labels[0]].id
                s_trans = SpeakerTranscript(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    speaker_id=spk_id,
                    start_time=turn["start"],
                    end_time=turn["end"],
                    text=turn["text"],                              # User-facing transcript text (Enhanced)
                    raw_text=turn.get("raw_text", turn["text"]),      # Permanent raw Whisper text for audit
                    enhanced_text=turn.get("enhanced_text", turn["text"]), # Explicit enhanced text
                    is_enhanced=turn.get("is_enhanced", False),
                    correction_notes=json.dumps(turn.get("corrections", [])),
                    layer=4
                )
                db.add(s_trans)

                # Update lineage records with speaker cluster and contextual enhancement stage
                for src_id in turn.get("source_segment_ids", []):
                    lineage = db.query(SegmentDataLineage).filter(
                        SegmentDataLineage.meeting_id == meeting_id,
                        SegmentDataLineage.segment_id == src_id
                    ).first()
                    if lineage:
                        lineage.speaker_cluster_id = turn["speaker_label"]
                        lineage.normalized_text = turn.get("enhanced_text")
                        lineage.display_text = turn.get("enhanced_text")
                        lineage.processing_stage = "CONTEXTUAL_ENHANCEMENT"
                        lineage.explanation = (
                            f"Contextual phonetic enhancement: {len(turn.get('corrections', []))} correction(s) applied"
                            if turn.get("is_enhanced") else "Raw transcript preserved (context verified)"
                        )

            AuditService.log_event(
                db,
                event_type="ENHANCEMENT_COMPLETED",
                description=f"Contextual transcript enhancement completed. {enhancement_result['total_corrections']} phonetic correction(s) applied across {len(enhanced_turns)} turn(s). Qwen3 used: {enhancement_result.get('qwen3_inference_used_for_enhancement', False)}.",
                meeting_id=meeting_id,
                metadata={
                    "total_corrections": enhancement_result["total_corrections"],
                    "qwen3_inference_used_for_enhancement": enhancement_result.get("qwen3_inference_used_for_enhancement", False)
                }
            )

            # Update speaker statistics and prune any unused speaker clusters
            active_speakers = []
            for label, spk_obj in list(speaker_entity_map.items()):
                turns_for_spk = [t for t in enhanced_turns if t["speaker_label"] == label]
                if turns_for_spk:
                    total_spk_time = sum(t["end"] - t["start"] for t in turns_for_spk)
                    spk_obj.speaking_time_seconds = round(total_spk_time, 2)
                    spk_obj.turn_count = len(turns_for_spk)
                    spk_obj.first_appearance_seconds = turns_for_spk[0]["start"]
                    spk_obj.last_appearance_seconds = turns_for_spk[-1]["end"]
                    active_speakers.append(label)
                else:
                    db.delete(spk_obj)
            db.commit()

            # ------------------------------------------------------------------
            # STEP 6: Generating AI insights (Qwen3 / Local LLM Layer 5)
            # Generated strictly from the Contextual Enhanced Transcript
            # ------------------------------------------------------------------
            self._update_job_status(db, meeting_id, 6, "Generating AI insights (Qwen3)", 85.0)
            target_engine = "QWEN3"
            meeting.translation_status = "NOT_STARTED"
            _free_memory_for_llm()
            meeting.ai_engine = "QWEN3"
            AuditService.log_event(
                db,
                event_type="QWEN3_STARTED",
                description=f"Beginning local Qwen3 meeting analysis using model '{local_llm_service.model_name}' on Ollama.",
                meeting_id=meeting_id,
                metadata={"model": local_llm_service.model_name, "provider": "Ollama", "ai_engine": target_engine}
            )

            try:
                ai_data = local_llm_service.generate_intelligence(
                    meeting_title=meeting.title,
                    speaker_turns=enhanced_turns,
                    ai_engine=target_engine,
                    allow_fallback=True,
                    meeting_date=_meeting_local_date(meeting),
                    on_progress=self._ai_progress_reporter(db, meeting_id, "Generating AI insights (Qwen3)")
                )
                meeting.ai_engine = ai_data.get("ai_engine", target_engine)
            except ModelMismatchException as me:
                err_detail = str(me)
                AuditService.log_event(
                    db,
                    event_type="MODEL_MISMATCH",
                    description=f"MODEL MISMATCH: {err_detail}. Expected {me.expected}, detected {me.detected}. Processing halted.",
                    meeting_id=meeting_id,
                    metadata={"expected": me.expected, "detected": me.detected, "error": err_detail}
                )
                meeting.status = "MODEL_MISMATCH"
                self._update_job_status(db, meeting_id, 6, "MODEL MISMATCH", 85.0, status="FAILED", error_message=err_detail)
                db.commit()
                return {
                    "success": False,
                    "status": "MODEL_MISMATCH",
                    "meeting_id": meeting_id,
                    "error": err_detail,
                    "expected": me.expected,
                    "detected": me.detected
                }
            except QwenUnavailableException as qe:
                err_detail = str(qe)
                AuditService.log_event(
                    db,
                    event_type="QWEN3_UNAVAILABLE",
                    description=f"QWEN3 UNAVAILABLE: Local Ollama service is not responding. {err_detail}",
                    meeting_id=meeting_id,
                    metadata={"model": local_llm_service.model_name, "provider": "Ollama", "error": err_detail, "status": "UNAVAILABLE"}
                )
                AuditService.log_event(
                    db,
                    event_type="QWEN3_FAILED",
                    description=f"Intelligence generation aborted: {err_detail}",
                    meeting_id=meeting_id,
                    metadata={"model": local_llm_service.model_name, "provider": "Ollama", "error": err_detail, "status": "FAILED"}
                )
                meeting.status = "QWEN3_UNAVAILABLE"
                self._update_job_status(db, meeting_id, 6, "QWEN3 UNAVAILABLE", 85.0, status="FAILED", error_message=err_detail)
                db.commit()
                return {
                    "success": False,
                    "status": "QWEN3_UNAVAILABLE",
                    "meeting_id": meeting_id,
                    "error": err_detail,
                    "can_retry": True
                }

            # Update meeting provenance
            meeting.ai_provider = ai_data.get("provider", "ollama")
            meeting.ai_model_family = ai_data.get("model_family", "Qwen3")
            meeting.ai_model_tag = ai_data.get("model_tag", local_llm_service.model_name)
            meeting.ai_model_digest = ai_data.get("model_digest")
            meeting.ai_processing_timestamp = ai_data.get("processing_timestamp", datetime.utcnow())

            # Clear old AI insights
            db.query(Topic).filter(Topic.meeting_id == meeting_id).delete()
            db.query(Decision).filter(Decision.meeting_id == meeting_id).delete()
            db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).delete()
            db.query(Deadline).filter(Deadline.meeting_id == meeting_id).delete()
            db.query(AiInsight).filter(AiInsight.meeting_id == meeting_id).delete()
            db.query(AiSource).filter(AiSource.meeting_id == meeting_id).delete()

            # Persist Executive Summary insight with provenance
            insight_summary = AiInsight(
                id=str(uuid.uuid4()),
                meeting_id=meeting_id,
                insight_type="summary",
                title="Executive Summary",
                content=ai_data["summary"],
                model_name=ai_data["model_name"],
                model_version=ai_data.get("model_version", "1.0"),
                provider=ai_data.get("provider", "ollama"),
                model_family=ai_data.get("model_family", "Qwen3"),
                model_tag=ai_data.get("model_tag", local_llm_service.model_name),
                model_digest=ai_data.get("model_digest"),
                processing_timestamp=ai_data.get("processing_timestamp", datetime.utcnow())
            )
            db.add(insight_summary)

            # Persist Key Points with provenance
            for kp in ai_data.get("key_points", []):
                kp_insight = AiInsight(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    insight_type="key_point",
                    title="Key Point",
                    content=kp,
                    model_name=ai_data["model_name"],
                    model_version=ai_data.get("model_version", "1.0"),
                    provider=ai_data.get("provider", "ollama"),
                    model_family=ai_data.get("model_family", "Qwen3"),
                    model_tag=ai_data.get("model_tag", local_llm_service.model_name),
                    model_digest=ai_data.get("model_digest"),
                    processing_timestamp=ai_data.get("processing_timestamp", datetime.utcnow())
                )
                db.add(kp_insight)

            # Persist Topics
            for top in ai_data.get("topics", []):
                t_obj = Topic(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    title=top["title"],
                    importance=top.get("importance", "MEDIUM"),
                    start_time=top.get("start_time"),
                    end_time=top.get("end_time")
                )
                db.add(t_obj)

            # Persist Decisions with Full Government Traceability & Model Provenance
            for dec in ai_data.get("decisions", []):
                spk_label = dec.get("speaker", "Speaker 1")
                spk_obj = speaker_entity_map.get(spk_label)
                dec_id = str(uuid.uuid4())
                d_obj = Decision(
                    id=dec_id,
                    meeting_id=meeting_id,
                    decision_text=dec["text"],
                    original_ai_text=dec["text"],
                    final_text=dec["text"],
                    source_speaker_id=spk_obj.id if spk_obj else None,
                    source_speaker_label=spk_label,
                    source_start_time=dec.get("start_time"),
                    source_end_time=dec.get("end_time"),
                    source_segment_ids=",".join(dec.get("source_segment_ids", [])),
                    ai_confidence=dec.get("confidence", 0.90),
                    provenance_label=dec.get("provenance_label", "AI-DERIVED"),
                    provider=dec.get("provider", ai_data.get("provider", "ollama")),
                    model_family=dec.get("model_family", ai_data.get("model_family", "Qwen3")),
                    model_tag=dec.get("model_tag", ai_data.get("model_tag", local_llm_service.model_name)),
                    model_version=dec.get("model_version", ai_data.get("model_version", "1.0")),
                    model_digest=dec.get("model_digest", ai_data.get("model_digest")),
                    processing_timestamp=dec.get("processing_timestamp", datetime.utcnow()),
                    verification_status="PROPOSED"
                )
                db.add(d_obj)

                # Add AiSource audit entry for traceability
                source_entry = AiSource(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    entity_type="decision",
                    entity_id=dec_id,
                    timestamp_start=dec.get("start_time", 0.0),
                    timestamp_end=dec.get("end_time", 0.0),
                    speaker_label=spk_label
                )
                db.add(source_entry)

            # Persist Action Items with Verification Architecture & Provenance
            for act in ai_data.get("action_items", []):
                spk_label = act.get("assigned_speaker", "Speaker 1")
                spk_obj = speaker_entity_map.get(spk_label)
                act_id = str(uuid.uuid4())
                a_obj = ActionItem(
                    id=act_id,
                    meeting_id=meeting_id,
                    task_description=act["task"],
                    original_ai_text=act["task"],
                    final_text=act["task"],
                    assigned_speaker_id=spk_obj.id if spk_obj else None,
                    assigned_speaker_label=spk_label,
                    assigned_name=act.get("assigned_name", spk_label),
                    deadline_text=act.get("deadline", "Pending Review"),
                    source_start_time=act.get("start_time"),
                    source_end_time=act.get("end_time"),
                    source_segment_ids=",".join(act.get("source_segment_ids", [])),
                    provenance_label=act.get("provenance_label", "AI-DERIVED"),
                    provider=act.get("provider", ai_data.get("provider", "ollama")),
                    model_family=act.get("model_family", ai_data.get("model_family", "Qwen3")),
                    model_tag=act.get("model_tag", ai_data.get("model_tag", local_llm_service.model_name)),
                    model_version=act.get("model_version", ai_data.get("model_version", "1.0")),
                    model_digest=act.get("model_digest", ai_data.get("model_digest")),
                    processing_timestamp=act.get("processing_timestamp", datetime.utcnow()),
                    verification_status="PROPOSED",
                    status="PENDING"
                )
                db.add(a_obj)

                source_entry = AiSource(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    entity_type="action_item",
                    entity_id=act_id,
                    timestamp_start=act.get("start_time", 0.0),
                    timestamp_end=act.get("end_time", 0.0),
                    speaker_label=spk_label
                )
                db.add(source_entry)

            # Persist Deadlines with Provenance
            for dl in ai_data.get("deadlines", []):
                dl_obj = Deadline(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    deadline_date_str=dl["date_str"],
                    description=dl["description"],
                    responsible_party=dl.get("responsible_party", "Designated Officer"),
                    source_timestamps=dl.get("timestamps", ""),
                    provenance_label=dl.get("provenance_label", "SOURCE VERIFIED"),
                    provider=dl.get("provider", ai_data.get("provider", "ollama")),
                    model_family=dl.get("model_family", ai_data.get("model_family", "Qwen3")),
                    model_tag=dl.get("model_tag", ai_data.get("model_tag", local_llm_service.model_name)),
                    model_version=dl.get("model_version", ai_data.get("model_version", "1.0")),
                    model_digest=dl.get("model_digest", ai_data.get("model_digest")),
                    processing_timestamp=dl.get("processing_timestamp", datetime.utcnow()),
                    verification_status="PROPOSED"
                )
                db.add(dl_obj)

            # Persist Structured Meeting Minutes (MoM)
            db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).delete()
            mom_obj = MeetingMinutes(
                id=str(uuid.uuid4()),
                meeting_id=meeting_id,
                title=f"Minutes of Proceedings: {meeting.title}",
                meeting_date=meeting.scheduled_date,
                location=meeting.location,
                attendees_json=json.dumps(speaker_labels),
                agenda=meeting.title,
                discussion_summary=ai_data["summary"],
                formal_mom_markdown=ai_data["formal_mom"],
                status="DRAFT",
                version=1
            )
            db.add(mom_obj)
            db.commit()

            AuditService.log_event(
                db,
                event_type="QWEN3_COMPLETED",
                description=f"Qwen3 extracted executive summary, {len(ai_data.get('decisions', []))} decisions, and {len(ai_data.get('action_items', []))} action items.",
                meeting_id=meeting_id
            )

            # ------------------------------------------------------------------
            # STEP 7: Saving results (Finalizing)
            # ------------------------------------------------------------------
            self._update_job_status(db, meeting_id, 7, "Saving results", 100.0, status="COMPLETED")
            meeting.status = "COMPLETED"

            # Finalize ProcessingRun (Point 19) — derived from actual execution
            total_elapsed = round(time.time() - start_overall, 2)
            proc_run.status = "COMPLETED"
            proc_run.completed_at = datetime.utcnow()
            proc_run.duration_seconds = total_elapsed
            proc_run.speaker_count = len(active_speakers) if 'active_speakers' in locals() else len(speaker_labels) if 'speaker_labels' in locals() else 0
            db.commit()

            AuditService.log_event(
                db,
                event_type="MEETING_PROCESSED_SUCCESSFULLY",
                description=(
                    f"Meeting '{meeting.title}' pipeline run #{proc_run.run_number} "
                    f"completed in {total_elapsed}s."
                ),
                meeting_id=meeting_id,
                metadata={"processing_run_id": processing_run_id, "duration": total_elapsed}
            )

            # Hindi + English transcripts are generated in the background: the minutes are
            # already available to the user while the translation fills in.
            if AUTO_TRANSLATE_TRANSCRIPT:
                self.start_transcript_translation(meeting_id)

            return {
                "success": True,
                "meeting_id": meeting_id,
                "processing_run_id": processing_run_id,
                "duration_seconds": total_elapsed,
                "speakers_count": proc_run.speaker_count,
                "decisions_count": len(ai_data.get("decisions", [])),
                "actions_count": len(ai_data.get("action_items", []))
            }

        except Exception as e:
            db.rollback()
            error_msg = f"{type(e).__name__}: {str(e)}"
            stack = traceback.format_exc()
            print(f"[Pipeline Error] {error_msg}\n{stack}")

            self._update_job_status(
                db,
                meeting_id=meeting_id,
                step=0,
                step_name="Pipeline Error",
                progress=0.0,
                status="FAILED",
                error=error_msg,
                details={"traceback": stack, "processing_run_id": processing_run_id}
            )

            # Finalize ProcessingRun as FAILED
            try:
                _run = db.query(ProcessingRun).filter(ProcessingRun.id == processing_run_id).first()
                if _run:
                    _run.status = "FAILED"
                    _run.completed_at = datetime.utcnow()
                    _run.duration_seconds = round(time.time() - start_overall, 2)
                    _run.error_message = error_msg[:500]
                    db.commit()
            except Exception:
                pass

            # Preserve meeting with FAILED status — NEVER delete recording!
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            if meeting:
                meeting.status = "FAILED"
                db.commit()

            AuditService.log_event(
                db,
                event_type="PIPELINE_FAILED",
                description=f"Pipeline run #{processing_run_id[:8]} failed: {error_msg}. Audio preserved intact.",
                meeting_id=meeting_id,
                metadata={"error": error_msg, "processing_run_id": processing_run_id}
            )

            return {
                "success": False,
                "meeting_id": meeting_id,
                "processing_run_id": processing_run_id,
                "error": error_msg
            }
        finally:
            db.close()

    def retry_qwen_inference(
        self,
        meeting_id: str,
        ai_engine: str = "QWEN3",
        allow_fallback: bool = False
    ) -> Dict[str, Any]:
        """
        Re-executes Step 6 (AI Insights) and Step 7 (MoM Persistence) using
        existing Layer 4 aligned transcripts.

        POINT 15 — Status Derivation:
        Meeting status is set ONLY from actual execution results.
        COMPLETED is written only when ALL steps succeed in THIS call.
        QWEN3_UNAVAILABLE / FAILED is set when THIS call actually fails.
        Manual DB overrides are NOT permitted.

        POINT 16 — Retry Attempt Tracking:
        Every call creates a new QwenRetryAttempt row with a unique attempt_id.
        Previous attempts remain permanently auditable.
        """
        db = SessionLocal()
        attempt_start = datetime.utcnow()
        attempt_id = str(uuid.uuid4())

        # --- Count previous attempts for this meeting ---
        prev_count = db.query(QwenRetryAttempt).filter(
            QwenRetryAttempt.meeting_id == meeting_id
        ).count()
        attempt_number = prev_count + 1

        # --- Create the attempt record immediately (status=RUNNING) ---
        identity = local_llm_service.get_model_identity()
        attempt_record = QwenRetryAttempt(
            id=attempt_id,
            meeting_id=meeting_id,
            attempt_number=attempt_number,
            trigger="MANUAL_RETRY" if attempt_number > 1 else "PIPELINE",
            model_tag=identity.get("model_tag", local_llm_service.model_name),
            model_digest=identity.get("model_digest"),
            provider=identity.get("provider", "Ollama"),
            started_at=attempt_start,
            status="RUNNING"
        )
        db.add(attempt_record)
        db.commit()

        def _finalize_attempt(status: str, error: str = None,
                              decisions_count: int = 0, actions_count: int = 0,
                              truncated: bool = False):
            """Write final attempt outcome — called exactly once per attempt."""
            end_time = datetime.utcnow()
            attempt_record.completed_at = end_time
            attempt_record.duration_seconds = round(
                (end_time - attempt_start).total_seconds(), 2)
            attempt_record.status = status
            attempt_record.error_message = error
            attempt_record.decisions_count = decisions_count
            attempt_record.actions_count = actions_count
            attempt_record.response_truncated = truncated
            db.commit()

        try:
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            if not meeting:
                _finalize_attempt("FAILED", f"Meeting '{meeting_id}' not found.")
                return {"success": False, "error": f"Meeting '{meeting_id}' not found."}

            AuditService.log_event(
                db,
                event_type="QWEN3_RETRY",
                description=(
                    f"Qwen3 retry attempt #{attempt_number} started for meeting "
                    f"{meeting_id[:8]} (attempt_id={attempt_id[:8]}, engine={ai_engine})."
                ),
                meeting_id=meeting_id,
                metadata={
                    "attempt_id": attempt_id,
                    "attempt_number": attempt_number,
                    "model": local_llm_service.model_name,
                    "provider": "Ollama",
                    "ai_engine": ai_engine
                }
            )

            # Retrieve existing Layer 4 speaker turns
            turns_records = db.query(SpeakerTranscript).filter(
                SpeakerTranscript.meeting_id == meeting_id
            ).order_by(SpeakerTranscript.start_time).all()

            if not turns_records:
                _finalize_attempt("FAILED", "No speaker transcript turns found for this meeting.")
                return {"success": False, "error": "No speaker transcript turns found for this meeting."}

            # Ensure turns have contextual enhancement (backfills legacy records if needed)
            has_unenhanced = any(not getattr(t, "is_enhanced", False) and not getattr(t, "enhanced_text", None) for t in turns_records)
            if has_unenhanced:
                turns_input = [
                    {"id": t.id, "start": t.start_time, "end": t.end_time, "speaker_label": t.speaker.speaker_label if t.speaker else "Speaker A", "text": t.raw_text or t.text}
                    for t in turns_records
                ]
                enh_res = transcript_enhancer_service.enhance_speaker_turns(
                    turns_input, meeting_title=meeting.title or "", use_llm=TRANSCRIPT_ENHANCER_USE_LLM
                )
                for orig_turn, enh_turn in zip(turns_records, enh_res["enhanced_turns"]):
                    if not orig_turn.raw_text:
                        orig_turn.raw_text = orig_turn.text
                    orig_turn.enhanced_text = enh_turn["enhanced_text"]
                    orig_turn.text = enh_turn["text"]
                    orig_turn.is_enhanced = enh_turn["is_enhanced"]
                    orig_turn.correction_notes = json.dumps(enh_turn.get("corrections", []))
                db.commit()

            aligned_turns = [
                {
                    "id": t.id,
                    "start": t.start_time,
                    "end": t.end_time,
                    "speaker_label": t.speaker.speaker_label if t.speaker else "Speaker A",
                    # t.text is the user-facing text and carries human corrections (Layer 6)
                    "text": t.text or t.enhanced_text,
                    "source_segment_ids": [t.transcript_segment_id] if t.transcript_segment_id else []
                }
                for t in turns_records
            ]

            speakers = db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()
            speaker_labels = [s.speaker_label for s in speakers]
            speaker_entity_map = {s.speaker_label: s for s in speakers}

            meeting.ai_engine = ai_engine
            db.commit()

            self._update_job_status(db, meeting_id, 6, "Retrying AI insights (Qwen3)", 85.0)
            _free_memory_for_llm()

            AuditService.log_event(
                db,
                event_type="QWEN3_STARTED",
                description=f"Qwen3 attempt #{attempt_number} inference starting (model: {local_llm_service.model_name}).",
                meeting_id=meeting_id,
                metadata={"attempt_id": attempt_id, "model": local_llm_service.model_name, "provider": "Ollama"}
            )

            # --- Run actual inference ---
            try:
                ai_data = local_llm_service.generate_intelligence(
                    meeting_title=meeting.title,
                    speaker_turns=aligned_turns,
                    ai_engine=ai_engine,
                    allow_fallback=allow_fallback,
                    meeting_date=_meeting_local_date(meeting),
                    on_progress=self._ai_progress_reporter(db, meeting_id, "Retrying AI insights (Qwen3)")
                )
            except ModelMismatchException as me:
                err_detail = str(me)
                AuditService.log_event(
                    db, event_type="MODEL_MISMATCH",
                    description=f"MODEL MISMATCH on attempt #{attempt_number}: {err_detail}.",
                    meeting_id=meeting_id,
                    metadata={"attempt_id": attempt_id, "expected": me.expected, "detected": me.detected}
                )
                meeting.status = "MODEL_MISMATCH"
                self._update_job_status(db, meeting_id, 6, "MODEL MISMATCH", 85.0, status="FAILED",
                                        error_message=err_detail)
                db.commit()
                _finalize_attempt("FAILED", err_detail)
                return {"success": False, "status": "MODEL_MISMATCH", "meeting_id": meeting_id,
                        "error": err_detail, "expected": me.expected, "detected": me.detected,
                        "attempt_id": attempt_id}

            except QwenUnavailableException as qe:
                err_detail = str(qe)
                # Determine if it was a timeout
                status_label = "TIMED_OUT" if "timed out" in err_detail.lower() else "FAILED"
                AuditService.log_event(
                    db, event_type="QWEN3_UNAVAILABLE",
                    description=f"Qwen3 attempt #{attempt_number} UNAVAILABLE: {err_detail}",
                    meeting_id=meeting_id,
                    metadata={"attempt_id": attempt_id, "model": local_llm_service.model_name,
                              "error": err_detail, "attempt_number": attempt_number}
                )
                # Meeting status = QWEN3_UNAVAILABLE — derived from THIS failure
                meeting.status = "QWEN3_UNAVAILABLE"
                self._update_job_status(db, meeting_id, 6, "QWEN3 UNAVAILABLE", 85.0, status="FAILED",
                                        error_message=err_detail)
                db.commit()
                _finalize_attempt(status_label, err_detail)
                return {"success": False, "status": "QWEN3_UNAVAILABLE", "meeting_id": meeting_id,
                        "error": err_detail, "can_retry": True, "attempt_id": attempt_id,
                        "attempt_number": attempt_number}

            # --- Inference succeeded — check for truncated response ---
            response_truncated = ai_data.get("_truncated", False)
            if response_truncated:
                AuditService.log_event(
                    db, event_type="QWEN3_RESPONSE_TRUNCATED",
                    description=(
                        f"Qwen3 attempt #{attempt_number}: Response JSON was truncated (num_predict limit). "
                        "Partial recovery applied. Consider increasing num_predict in local_llm.py."
                    ),
                    meeting_id=meeting_id,
                    metadata={"attempt_id": attempt_id, "model": local_llm_service.model_name}
                )

            # Update meeting provenance
            meeting.ai_provider = ai_data.get("provider", "ollama")
            meeting.ai_model_family = ai_data.get("model_family", "Qwen3")
            meeting.ai_model_tag = ai_data.get("model_tag", local_llm_service.model_name)
            meeting.ai_model_digest = ai_data.get("model_digest")
            meeting.ai_processing_timestamp = datetime.utcnow()

            # Clear old AI insights
            db.query(Topic).filter(Topic.meeting_id == meeting_id).delete()
            db.query(Decision).filter(Decision.meeting_id == meeting_id).delete()
            db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).delete()
            db.query(Deadline).filter(Deadline.meeting_id == meeting_id).delete()
            db.query(AiInsight).filter(AiInsight.meeting_id == meeting_id).delete()
            db.query(AiSource).filter(AiSource.meeting_id == meeting_id).delete()

            # Persist Executive Summary
            insight_summary = AiInsight(
                id=str(uuid.uuid4()), meeting_id=meeting_id,
                insight_type="summary", title="Executive Summary",
                content=ai_data["summary"],
                model_name=ai_data["model_name"],
                model_version=ai_data.get("model_version", "1.0"),
                provider=ai_data.get("provider", "ollama"),
                model_family=ai_data.get("model_family", "Qwen3"),
                model_tag=ai_data.get("model_tag", local_llm_service.model_name),
                model_digest=ai_data.get("model_digest"),
                processing_timestamp=ai_data.get("processing_timestamp", datetime.utcnow())
            )
            db.add(insight_summary)

            # Persist Key Points
            for kp in ai_data.get("key_points", []):
                kp_insight = AiInsight(
                    id=str(uuid.uuid4()), meeting_id=meeting_id,
                    insight_type="key_point", title="Key Point", content=kp,
                    model_name=ai_data["model_name"],
                    model_version=ai_data.get("model_version", "1.0"),
                    provider=ai_data.get("provider", "ollama"),
                    model_family=ai_data.get("model_family", "Qwen3"),
                    model_tag=ai_data.get("model_tag", local_llm_service.model_name),
                    model_digest=ai_data.get("model_digest"),
                    processing_timestamp=ai_data.get("processing_timestamp", datetime.utcnow())
                )
                db.add(kp_insight)

            # Persist Topics
            for top in ai_data.get("topics", []):
                t_obj = Topic(
                    id=str(uuid.uuid4()), meeting_id=meeting_id,
                    title=top["title"], start_time=top.get("start_time", 0.0),
                    end_time=top.get("end_time", 0.0), importance=top.get("importance", "MEDIUM")
                )
                db.add(t_obj)

            # Persist Decisions
            for dec in ai_data.get("decisions", []):
                spk_label = dec.get("speaker", "Speaker 1")
                spk_obj = speaker_entity_map.get(spk_label)
                dec_id = str(uuid.uuid4())
                d_obj = Decision(
                    id=dec_id, meeting_id=meeting_id,
                    decision_text=dec["text"], original_ai_text=dec["text"], final_text=dec["text"],
                    source_speaker_id=spk_obj.id if spk_obj else None,
                    source_speaker_label=spk_label,
                    source_start_time=dec.get("start_time"),
                    source_end_time=dec.get("end_time"),
                    source_segment_ids=",".join(dec.get("source_segment_ids", [])),
                    provenance_label=dec.get("provenance_label", "REAL QWEN3 LOCAL INFERENCE"),
                    provider=dec.get("provider", ai_data.get("provider", "ollama")),
                    model_family=dec.get("model_family", ai_data.get("model_family", "Qwen3")),
                    model_tag=dec.get("model_tag", ai_data.get("model_tag", local_llm_service.model_name)),
                    model_version=dec.get("model_version", ai_data.get("model_version", "1.0")),
                    model_digest=dec.get("model_digest", ai_data.get("model_digest")),
                    processing_timestamp=dec.get("processing_timestamp", datetime.utcnow()),
                    verification_status="PROPOSED"
                )
                db.add(d_obj)
                db.add(AiSource(
                    id=str(uuid.uuid4()), meeting_id=meeting_id,
                    entity_type="decision", entity_id=dec_id,
                    timestamp_start=dec.get("start_time", 0.0),
                    timestamp_end=dec.get("end_time", 0.0), speaker_label=spk_label
                ))

            # Persist Action Items
            for act in ai_data.get("action_items", []):
                spk_label = act.get("assigned_speaker", "Speaker 1")
                spk_obj = speaker_entity_map.get(spk_label)
                act_id = str(uuid.uuid4())
                a_obj = ActionItem(
                    id=act_id, meeting_id=meeting_id,
                    task_description=act["task"], original_ai_text=act["task"], final_text=act["task"],
                    assigned_speaker_id=spk_obj.id if spk_obj else None,
                    assigned_speaker_label=spk_label,
                    assigned_name=act.get("assigned_name", spk_label),
                    deadline_text=act.get("deadline", "Not specified"),
                    source_start_time=act.get("start_time"),
                    source_end_time=act.get("end_time"),
                    source_segment_ids=",".join(act.get("source_segment_ids", [])),
                    provenance_label=act.get("provenance_label", "REAL QWEN3 LOCAL INFERENCE"),
                    provider=act.get("provider", ai_data.get("provider", "ollama")),
                    model_family=act.get("model_family", ai_data.get("model_family", "Qwen3")),
                    model_tag=act.get("model_tag", ai_data.get("model_tag", local_llm_service.model_name)),
                    model_version=act.get("model_version", ai_data.get("model_version", "1.0")),
                    model_digest=act.get("model_digest", ai_data.get("model_digest")),
                    processing_timestamp=act.get("processing_timestamp", datetime.utcnow()),
                    verification_status="PROPOSED", status="PENDING"
                )
                db.add(a_obj)
                db.add(AiSource(
                    id=str(uuid.uuid4()), meeting_id=meeting_id,
                    entity_type="action_item", entity_id=act_id,
                    timestamp_start=act.get("start_time", 0.0),
                    timestamp_end=act.get("end_time", 0.0), speaker_label=spk_label
                ))

            # Persist Deadlines
            for dl in ai_data.get("deadlines", []):
                dl_obj = Deadline(
                    id=str(uuid.uuid4()), meeting_id=meeting_id,
                    deadline_date_str=dl["date_str"], description=dl["description"],
                    responsible_party=dl.get("responsible_party", "Designated Officer"),
                    source_timestamps=dl.get("timestamps", ""),
                    provenance_label=dl.get("provenance_label", "REAL QWEN3 LOCAL INFERENCE"),
                    provider=dl.get("provider", ai_data.get("provider", "ollama")),
                    model_family=dl.get("model_family", ai_data.get("model_family", "Qwen3")),
                    model_tag=dl.get("model_tag", ai_data.get("model_tag", local_llm_service.model_name)),
                    model_version=dl.get("model_version", ai_data.get("model_version", "1.0")),
                    model_digest=dl.get("model_digest", ai_data.get("model_digest")),
                    processing_timestamp=dl.get("processing_timestamp", datetime.utcnow()),
                    verification_status="PROPOSED"
                )
                db.add(dl_obj)

            # Persist MoM
            db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).delete()
            mom_obj = MeetingMinutes(
                id=str(uuid.uuid4()), meeting_id=meeting_id,
                title=f"Minutes of Proceedings: {meeting.title}",
                meeting_date=meeting.scheduled_date, location=meeting.location,
                attendees_json=json.dumps(speaker_labels), agenda=meeting.title,
                discussion_summary=ai_data["summary"],
                formal_mom_markdown=ai_data["formal_mom"],
                status="DRAFT", version=1
            )
            db.add(mom_obj)

            AuditService.log_event(
                db, event_type="QWEN3_COMPLETED",
                description=(
                    f"Qwen3 attempt #{attempt_number} completed: "
                    f"{len(ai_data.get('decisions', []))} decisions, "
                    f"{len(ai_data.get('action_items', []))} action items."
                ),
                meeting_id=meeting_id,
                metadata={"attempt_id": attempt_id, "model": ai_data["model_name"],
                          "provider": ai_data.get("provider", "Ollama")}
            )

            # --- POINT 15: Status derived from actual execution — set COMPLETED only now ---
            self._update_job_status(db, meeting_id, 7, "Saving results", 100.0, status="COMPLETED")
            meeting.status = "COMPLETED"
            db.commit()

            _finalize_attempt(
                status="COMPLETED",
                decisions_count=len(ai_data.get("decisions", [])),
                actions_count=len(ai_data.get("action_items", [])),
                truncated=response_truncated
            )

            if AUTO_TRANSLATE_TRANSCRIPT and ai_engine != "DETERMINISTIC_FALLBACK":
                self.start_transcript_translation(meeting_id)

            return {
                "success": True,
                "meeting_id": meeting_id,
                "status": "COMPLETED",
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "decisions_count": len(ai_data.get("decisions", [])),
                "actions_count": len(ai_data.get("action_items", [])),
                "response_truncated": response_truncated
            }

        except Exception as ex:
            import traceback as tb_mod
            err_detail = str(ex)
            tb_str = tb_mod.format_exc()
            try:
                AuditService.log_event(
                    db, event_type="QWEN3_RETRY_FAILED",
                    description=f"Qwen3 attempt #{attempt_number} failed with unexpected error: {err_detail}",
                    meeting_id=meeting_id,
                    metadata={"attempt_id": attempt_id, "error": err_detail, "traceback": tb_str[:500]}
                )
                db.commit()
            except Exception:
                pass
            _finalize_attempt("FAILED", err_detail)
            db.rollback()
            print(f"[MeetingPipeline] retry_qwen_inference attempt #{attempt_number} FAILED: {err_detail}\n{tb_str}")
            return {"success": False, "error": err_detail, "attempt_id": attempt_id,
                    "attempt_number": attempt_number, "traceback": tb_str[:500]}
        finally:
            db.close()

    # ------------------------------------------------------------------
    # Hindi + English transcript generation
    # ------------------------------------------------------------------
    _translation_lock = threading.Lock()
    _translations_running: set = set()

    def start_transcript_translation(self, meeting_id: str, force: bool = False) -> bool:
        """Start bilingual transcript generation in a background thread. False if already running."""
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return False
        with self._translation_lock:
            if meeting_id in self._translations_running:
                return False
            self._translations_running.add(meeting_id)

        def _worker():
            try:
                self.translate_meeting_transcript(meeting_id, force=force)
            finally:
                with self._translation_lock:
                    self._translations_running.discard(meeting_id)
                    idle = not self._translations_running
                if idle:
                    _release_llm_after_use()

        threading.Thread(target=_worker, daemon=True, name=f"translate-{meeting_id[:8]}").start()
        return True

    def is_translation_running(self, meeting_id: str) -> bool:
        with self._translation_lock:
            return meeting_id in self._translations_running

    def translate_meeting_transcript(self, meeting_id: str, force: bool = False) -> Dict[str, Any]:
        """
        Fill SpeakerTranscript.text_hi / text_en for every turn of the meeting.

        The original transcript (text / raw_text) is never modified. Turns that are already in
        the target language are copied as they are; the rest go through the local LLM in
        batches. Each finished batch is committed, so the UI shows progress and an interrupted
        run continues from where it stopped (only turns without a translation are processed).
        """
        db = SessionLocal()
        started = time.time()
        try:
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            if not meeting:
                return {"success": False, "error": "Meeting not found."}

            turns = db.query(SpeakerTranscript).filter(
                SpeakerTranscript.meeting_id == meeting_id
            ).order_by(SpeakerTranscript.start_time).all()
            if not turns:
                meeting.translation_status = "COMPLETED"
                db.commit()
                return {"success": True, "turns": 0}

            if force:
                for t in turns:
                    t.text_hi = None
                    t.text_en = None
                    t.text_hinglish = None

            meeting.translation_status = "RUNNING"
            db.commit()
            AuditService.log_event(
                db,
                event_type="TRANSLATION_STARTED",
                description=f"Generating Hinglish, Hindi, and English transcripts for {len(turns)} turn(s) with local model '{local_llm_service.model_name}'.",
                meeting_id=meeting_id
            )

            turn_ids = [t.id for t in turns]
            source_lines = [(t.text or t.enhanced_text or t.raw_text or "") for t in turns]
            errors = []

            for target, column in (("hinglish", "text_hinglish"), ("hi", "text_hi"), ("en", "text_en")):
                todo = [i for i, t in enumerate(turns) if not getattr(t, column)]
                if not todo:
                    continue

                def _save(batch: Dict[int, str], _column=column):
                    for line_idx, value in batch.items():
                        row = db.query(SpeakerTranscript).filter(SpeakerTranscript.id == turn_ids[line_idx]).first()
                        if row is not None and not getattr(row, _column):
                            setattr(row, _column, value)
                    db.commit()

                # Lines that already have this language are sent as empty so they are skipped,
                # while line positions (used for context) stay intact.
                lines = [source_lines[i] if i in set(todo) else "" for i in range(len(turns))]
                _, err = local_llm_service.translate_lines(lines, target, on_progress=_save)
                if err:
                    errors.append(f"{target}: {err}")

            db.expire_all()
            turns = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).all()
            missing = sum(
                1 for t in turns
                if (t.text or "").strip() and (not t.text_hi or not t.text_en or not getattr(t, "text_hinglish", None))
            )
            done_any = any(t.text_hi or t.text_en or getattr(t, "text_hinglish", None) for t in turns)
            meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
            if missing == 0:
                status = "COMPLETED"
            elif done_any and any(t.text_en and t.text_hi and getattr(t, "text_hinglish", None) for t in turns):
                status = "PARTIAL"
            else:
                status = "FAILED"
            meeting.translation_status = status
            db.commit()

            elapsed = round(time.time() - started, 1)
            AuditService.log_event(
                db,
                event_type="TRANSLATION_COMPLETED" if status == "COMPLETED" else "TRANSLATION_INCOMPLETE",
                description=(
                    f"Hinglish/Hindi/English transcript generation {status} in {elapsed}s: "
                    f"{len(turns) - missing}/{len(turns)} turn(s) available in all 3 languages."
                    + (f" Errors: {'; '.join(errors)[:300]}" if errors else "")
                ),
                meeting_id=meeting_id,
                metadata={"status": status, "missing_turns": missing, "duration": elapsed, "errors": errors[:5]}
            )
            return {"success": status == "COMPLETED", "status": status, "missing_turns": missing,
                    "duration_seconds": elapsed, "errors": errors}

        except Exception as e:
            db.rollback()
            print(f"[Pipeline] Transcript translation failed: {e}\n{traceback.format_exc()}")
            try:
                meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
                if meeting:
                    meeting.translation_status = "FAILED"
                    db.commit()
            except Exception:
                pass
            return {"success": False, "status": "FAILED", "error": str(e)}
        finally:
            db.close()

# Singleton instance
meeting_pipeline = MeetingPipeline()
