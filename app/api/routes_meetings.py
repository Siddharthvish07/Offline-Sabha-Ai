"""
Sabha AI - Meetings Management API Routes
Governs lifecycle: Create -> Record -> Pause -> End -> Process -> View -> Edit -> Q&A -> Delete.
"""

import json
import uuid
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, UploadFile, File, Form
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database.schema import (
    Meeting, Recording, Transcript, TranscriptSegment,
    Speaker, SpeakerSegment, SpeakerTranscript, Topic,
    Decision, ActionItem, Deadline, AiInsight, AiSource,
    MeetingMinutes, ProcessingJob, AuditLog, SegmentDataLineage
)
from app.services.audio_recorder import audio_recorder
from app.services.meeting_pipeline import meeting_pipeline
from app.services.local_llm import local_llm_service
from app.services.system_health import system_health_service
from app.core.audit import AuditService
from app.core.security import SecurityManager
from app.config import STORAGE_DIR, RECORDINGS_DIR, EXPORTS_DIR, LOCAL_LLM_MODEL

router = APIRouter(prefix="/api/meetings", tags=["Meeting Lifecycle"])

class StartMeetingRequest(BaseModel):
    title: str = "Institutional Review Meeting"
    department: str = "General Administration"
    chair_person: str = "Designated Chairperson"
    location: str = "Conference Room 1"
    model_profile: str = "BALANCED"  # FAST, BALANCED, ACCURATE
    device_index: Optional[int] = None
    language_code: Optional[str] = "auto"

class EditTranscriptTurnRequest(BaseModel):
    turn_id: str
    new_text: str
    speaker_id: Optional[str] = None
    operator_name: str = "OFFLINE_OFFICER"

class UpdateSpeakerNameRequest(BaseModel):
    display_name: str

class QARequest(BaseModel):
    question: str

class UpdateMinutesRequest(BaseModel):
    formal_mom_markdown: str
    status: str = "DRAFT"  # DRAFT, APPROVED, FINALIZED
    approved_by: Optional[str] = None

class SecureDeleteRequest(BaseModel):
    delete_audio: bool = True
    delete_exports: bool = True
    delete_database_records: bool = True
    delete_associated_files: Optional[bool] = None
    delete_from_db: Optional[bool] = None
    confirmation: bool = False
    operator: str = "OFFLINE_OPERATOR"

# ==============================================================================
# 1. START MEETING & RECORDING
# ==============================================================================
@router.post("/start")
def start_meeting(req: StartMeetingRequest, db: Session = Depends(get_db)):
    """Initialize a new meeting and engage physical microphone recording"""
    # Startup Health Check Guard: Do not allow meeting start if critical components fail
    can_start, fail_reason = system_health_service.can_start_meeting()
    if not can_start:
        raise HTTPException(
            status_code=400,
            detail=f"STARTUP HEALTH CHECK FAILED: {fail_reason}. Resolve hardware/storage diagnostics before recording."
        )

    meeting_id = str(uuid.uuid4())
    meeting = Meeting(
        id=meeting_id,
        title=req.title.strip() or "Untitled Meeting",
        department=req.department.strip() or "General Administration",
        chair_person=req.chair_person.strip() or "Chairperson",
        location=req.location.strip() or "Room 1",
        scheduled_date=datetime.utcnow(),
        status="RECORDING",
        model_profile=req.model_profile,
        language_code=req.language_code or "auto"
    )
    db.add(meeting)
    db.commit()

    # Engage hardware microphone
    try:
        wav_path = audio_recorder.start_recording(meeting_id=meeting_id, device_index=req.device_index)
    except Exception as e:
        meeting.status = "FAILED"
        db.commit()
        raise HTTPException(status_code=500, detail=f"Failed to engage audio recording hardware: {e}")

    AuditService.log_event(
        db,
        event_type="MEETING_STARTED",
        description=f"Meeting '{meeting.title}' started. Recording initiated to {wav_path.name}.",
        meeting_id=meeting_id
    )

    return {
        "status": "RECORDING",
        "meeting_id": meeting_id,
        "title": meeting.title,
        "wav_file": str(wav_path)
    }

# ==============================================================================
# 2. PAUSE / RESUME RECORDING
# ==============================================================================
@router.post("/{meeting_id}/pause")
def pause_meeting(meeting_id: str, db: Session = Depends(get_db)):
    """Pause meeting recording (e.g. lunch break or closed-door recess)"""
    audio_recorder.pause_recording(meeting_id)
    AuditService.log_event(
        db,
        event_type="MEETING_PAUSED",
        description="Meeting audio recording paused by operator.",
        meeting_id=meeting_id
    )
    return {"status": "PAUSED", "meeting_id": meeting_id}

@router.post("/{meeting_id}/resume")
def resume_meeting(meeting_id: str, db: Session = Depends(get_db)):
    """Resume recording"""
    audio_recorder.resume_recording(meeting_id)
    AuditService.log_event(
        db,
        event_type="MEETING_RESUMED",
        description="Meeting audio recording resumed.",
        meeting_id=meeting_id
    )
    return {"status": "RECORDING", "meeting_id": meeting_id}

@router.post("/{meeting_id}/restart")
def restart_meeting(meeting_id: str, db: Session = Depends(get_db)):
    """Restart recording from 00:00 for the active meeting"""
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    try:
        wav_path = audio_recorder.restart_recording(meeting_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to restart audio recording: {e}")

    meeting.status = "RECORDING"
    db.commit()

    AuditService.log_event(
        db,
        event_type="MEETING_RESTARTED",
        description=f"Meeting audio recording restarted from 00:00 to {wav_path.name}.",
        meeting_id=meeting_id
    )
    return {"status": "RECORDING", "meeting_id": meeting_id}

class PostMeetingNameRequest(BaseModel):
    title: Optional[str] = None

# ==============================================================================
# 3. END MEETING RECORDING & MEETING NAME WORKFLOW
# ==============================================================================
@router.post("/{meeting_id}/stop")
def stop_meeting_recording(meeting_id: str, db: Session = Depends(get_db)):
    """
    Step 4: Immediately stop microphone, stop timer, finalize WAV,
    save original recording, generate SHA-256, and prepare for meeting name entry.
    """
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    duration_seconds = 0.0
    wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
    if audio_recorder.is_recording():
        wav_path, duration_seconds = audio_recorder.stop_recording(meeting_id)
        meeting.duration_seconds = round(duration_seconds, 2)
        meeting.status = "ENDED"
        db.commit()

    # Generate & store SHA-256
    sha256 = SecurityManager.calculate_file_sha256(wav_path) if wav_path.exists() else None
    rec = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
    if not rec:
        rec = Recording(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            file_path=str(wav_path),
            file_size_bytes=wav_path.stat().st_size if wav_path.exists() else 0,
            duration_seconds=meeting.duration_seconds,
            sha256_hash=sha256
        )
        db.add(rec)
    else:
        rec.sha256_hash = sha256
        rec.file_size_bytes = wav_path.stat().st_size if wav_path.exists() else 0
        rec.duration_seconds = meeting.duration_seconds
    db.commit()

    AuditService.log_event(
        db,
        event_type="MEETING_ENDED",
        description=f"Physical meeting recording stopped. Audio saved to {wav_path.name} (SHA-256: {sha256[:16] if sha256 else 'N/A'}...). Awaiting meeting name confirmation.",
        meeting_id=meeting_id
    )

    now = datetime.now()
    default_name = f"Physical Meeting — {now.strftime('%d %b %Y')} {now.strftime('%H:%M')}"

    return {
        "status": "RECORDED",
        "meeting_status": "ENDED",
        "meeting_id": meeting_id,
        "duration_seconds": meeting.duration_seconds,
        "sha256_hash": sha256,
        "default_title": meeting.title if (meeting.title and not meeting.title.startswith("Untitled")) else default_name
    }

@router.post("/{meeting_id}/continue_processing")
def continue_meeting_processing(
    meeting_id: str,
    req: Optional[PostMeetingNameRequest] = None,
    db: Session = Depends(get_db)
):
    """
    Step 5: User submits meeting name and triggers offline AI processing pipeline.
    """
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    if req and req.title and req.title.strip():
        meeting.title = req.title.strip()
    meeting.status = "PROCESSING"
    db.commit()

    wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
    def _run_worker(mid: str, p: Path, prof: str, lang: Optional[str]):
        meeting_pipeline.run_pipeline(mid, p, prof, lang)

    worker_thread = threading.Thread(
        target=_run_worker,
        args=(meeting_id, wav_path, meeting.model_profile, meeting.language_code),
        daemon=True
    )
    worker_thread.start()

    AuditService.log_event(
        db,
        event_type="PIPELINE_INITIATED",
        description=f"Processing pipeline initiated for '{meeting.title}' (Duration: {meeting.duration_seconds}s).",
        meeting_id=meeting_id
    )

    return {
        "status": "PROCESSING",
        "meeting_id": meeting_id,
        "title": meeting.title,
        "duration_seconds": meeting.duration_seconds
    }

@router.post("/{meeting_id}/end")
def end_meeting(
    meeting_id: str,
    req: Optional[PostMeetingNameRequest] = None,
    db: Session = Depends(get_db)
):
    """End recording session, optionally set meeting name, and queue offline AI processing"""
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    # Stop audio recorder if still running
    wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
    if audio_recorder.is_recording():
        wav_path, duration_seconds = audio_recorder.stop_recording(meeting_id)
        meeting.duration_seconds = round(duration_seconds, 2)

    if req and req.title and req.title.strip():
        meeting.title = req.title.strip()

    meeting.status = "PROCESSING"
    db.commit()

    AuditService.log_event(
        db,
        event_type="MEETING_ENDED",
        description=f"Meeting recording ended for '{meeting.title}'. Total duration: {meeting.duration_seconds:.1f}s. Preparing pipeline.",
        meeting_id=meeting_id
    )

    def _run_worker(mid: str, p: Path, prof: str, lang: Optional[str]):
        meeting_pipeline.run_pipeline(mid, p, prof, lang)

    worker_thread = threading.Thread(
        target=_run_worker,
        args=(meeting_id, wav_path, meeting.model_profile, meeting.language_code),
        daemon=True
    )
    worker_thread.start()

    return {
        "status": "PROCESSING",
        "meeting_id": meeting_id,
        "title": meeting.title,
        "duration_seconds": meeting.duration_seconds
    }

# ==============================================================================
# 4. MANUAL IMPORT / RETRY PROCESSING
# ==============================================================================
@router.post("/{meeting_id}/process")
def trigger_processing(meeting_id: str, db: Session = Depends(get_db)):
    """Retry or manually run AI pipeline on existing recorded meeting audio"""
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=400, detail="Recording audio file does not exist.")

    def _run_worker(mid: str, p: Path, prof: str, lang: Optional[str]):
        meeting_pipeline.run_pipeline(mid, p, prof, lang)

    worker_thread = threading.Thread(
        target=_run_worker,
        args=(meeting_id, wav_path, meeting.model_profile, meeting.language_code),
        daemon=True
    )
    worker_thread.start()

    return {"status": "PROCESSING", "meeting_id": meeting_id}

@router.post("/import_audio")
async def import_audio_file(
    file: UploadFile = File(...),
    title: str = Form("Imported Physical Meeting Recording"),
    department: str = Form("General Administration"),
    chair_person: str = Form("Lead Officer"),
    model_profile: str = Form("BALANCED"),
    db: Session = Depends(get_db)
):
    """Allow importing an external audio WAV recording taken by physical institutional voice recorder"""
    meeting_id = str(uuid.uuid4())
    dest_path = RECORDINGS_DIR / f"{meeting_id}.wav"

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    meeting = Meeting(
        id=meeting_id,
        title=title,
        department=department,
        chair_person=chair_person,
        status="PROCESSING",
        model_profile=model_profile
    )
    db.add(meeting)
    db.commit()

    AuditService.log_event(
        db,
        event_type="AUDIO_IMPORTED",
        description=f"Imported external audio file '{file.filename}' for meeting '{title}'.",
        meeting_id=meeting_id
    )

    def _run_worker(mid: str, p: Path, prof: str):
        meeting_pipeline.run_pipeline(mid, p, prof)

    threading.Thread(target=_run_worker, args=(meeting_id, dest_path, model_profile), daemon=True).start()

    return {"status": "PROCESSING", "meeting_id": meeting_id}

# ==============================================================================
# 5. PROCESSING PROGRESS STATUS
# ==============================================================================
@router.get("/{meeting_id}/processing_status")
def get_processing_status(meeting_id: str, db: Session = Depends(get_db)):
    """Provides granular 7-step progress for the Processing Screen"""
    job = db.query(ProcessingJob).filter(ProcessingJob.meeting_id == meeting_id).first()
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()

    if not job:
        return {
            "current_step": 1,
            "step_name": "Preparing processing",
            "progress_percent": 5.0,
            "status": meeting.status if meeting else "UNKNOWN",
            "error_message": None
        }

    # Live note from the AI step ("part 2 of 3: writing the minutes"), only while it is running
    step_note = None
    if job.current_step == 6 and job.status == "RUNNING" and job.step_details_json:
        try:
            step_note = json.loads(job.step_details_json).get("note")
        except Exception:
            step_note = None

    return {
        "current_step": job.current_step,
        "step_name": job.step_name,
        "step_note": step_note,
        "progress_percent": job.progress_percent,
        "status": meeting.status if (meeting and meeting.status == "QWEN3_UNAVAILABLE") else job.status,
        "error_message": job.error_message,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "ai_engine": meeting.ai_engine if meeting else "QWEN3",
        "llm_model": meeting.llm_model if meeting else None
    }

@router.post("/{meeting_id}/retry_qwen")
def retry_meeting_qwen(meeting_id: str, db: Session = Depends(get_db)):
    """
    Retry Qwen3 inference for a meeting when Ollama was restarted.
    Re-runs Step 6 & 7 on existing Layer 4 speaker turns without altering audio or raw transcripts.
    """
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    def _worker():
        meeting_pipeline.retry_qwen_inference(meeting_id=meeting_id, ai_engine="QWEN3", allow_fallback=False)

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "RETRYING", "meeting_id": meeting_id, "ai_engine": "QWEN3"}

@router.post("/{meeting_id}/use_fallback")
def use_meeting_fallback(meeting_id: str, db: Session = Depends(get_db)):
    """
    Explicitly trigger deterministic local NLP fallback when Qwen3 is unavailable.
    Labels results explicitly as DETERMINISTIC LOCAL FALLBACK.
    """
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    def _worker():
        meeting_pipeline.retry_qwen_inference(meeting_id=meeting_id, ai_engine="DETERMINISTIC_FALLBACK", allow_fallback=True)

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "FALLBACK_PROCESSING", "meeting_id": meeting_id, "ai_engine": "DETERMINISTIC_FALLBACK"}

@router.post("/{meeting_id}/regenerate")
def regenerate_meeting_mom(meeting_id: str, db: Session = Depends(get_db)):
    """
    Regenerate AI insights and Minutes of Meeting (MoM) for an existing meeting,
    even if it has already completed previously.
    """
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    has_turns = db.query(SpeakerTranscript.id).filter(
        SpeakerTranscript.meeting_id == meeting_id
    ).first() is not None

    recording = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
    wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
    if not wav_path.exists() and recording and recording.file_path:
        alt_path = Path(recording.file_path)
        if alt_path.exists():
            wav_path = alt_path

    if not has_turns and not wav_path.exists():
        raise HTTPException(
            status_code=400,
            detail="Neither speaker transcript turns nor recording audio file exist for regeneration."
        )

    # Reset ProcessingJob synchronously so UI polling never reads stale COMPLETED/FAILED state
    job = db.query(ProcessingJob).filter(ProcessingJob.meeting_id == meeting_id).first()
    if not job:
        job = ProcessingJob(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            current_step=6 if has_turns else 1,
            step_name="Regenerating MoM & AI insights" if has_turns else "Preparing processing",
            progress_percent=85.0 if has_turns else 5.0,
            status="RUNNING",
            started_at=datetime.utcnow()
        )
        db.add(job)
    else:
        job.current_step = 6 if has_turns else 1
        job.step_name = "Regenerating MoM & AI insights" if has_turns else "Preparing processing"
        job.progress_percent = 85.0 if has_turns else 5.0
        job.status = "RUNNING"
        job.error_message = None
        job.step_details_json = None
        job.completed_at = None

    meeting.status = "PROCESSING"
    db.commit()

    AuditService.log_event(
        db,
        event_type="MOM_REGENERATION_STARTED",
        description=f"Regeneration triggered for meeting '{meeting.title}' (mode={'AI_MOM' if has_turns else 'FULL_PIPELINE'}).",
        meeting_id=meeting_id
    )

    if has_turns:
        def _worker():
            meeting_pipeline.retry_qwen_inference(meeting_id=meeting_id, ai_engine="QWEN3", allow_fallback=False)
        threading.Thread(target=_worker, daemon=True).start()
        return {"status": "PROCESSING", "meeting_id": meeting_id, "mode": "AI_MOM"}
    else:
        def _worker(mid: str, p: Path, prof: str, lang: Optional[str]):
            meeting_pipeline.run_pipeline(mid, p, prof, lang)
        threading.Thread(
            target=_worker,
            args=(meeting_id, wav_path, meeting.model_profile, meeting.language_code),
            daemon=True
        ).start()
        return {"status": "PROCESSING", "meeting_id": meeting_id, "mode": "FULL_PIPELINE"}


# ==============================================================================
# 6. MEETING DETAILS & RESULTS
# ==============================================================================
@router.get("/{meeting_id}")
def get_meeting_details(meeting_id: str, db: Session = Depends(get_db)):
    """Fetch complete meeting metadata, summary, and aggregate metrics"""
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    recording = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
    speakers = db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()
    insights = db.query(AiInsight).filter(AiInsight.meeting_id == meeting_id).all()
    decisions_count = db.query(Decision).filter(Decision.meeting_id == meeting_id).count()
    actions_count = db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).count()

    summary_insight = next((i for i in insights if i.insight_type == "summary"), None)
    key_points = [i.content for i in insights if i.insight_type == "key_point"]

    return {
        "id": meeting.id,
        "title": meeting.title,
        "department": meeting.department,
        "chair_person": meeting.chair_person,
        "location": meeting.location,
        "scheduled_date": meeting.scheduled_date.isoformat() if meeting.scheduled_date else None,
        "duration_seconds": meeting.duration_seconds,
        "status": meeting.status,
        "model_profile": meeting.model_profile,
        "ai_engine": meeting.ai_engine or "QWEN3",
        "llm_model": meeting.llm_model or LOCAL_LLM_MODEL,
        "ai_model_family": getattr(meeting, "ai_model_family", None) or "Qwen3",
        "ai_model_tag": getattr(meeting, "ai_model_tag", None) or LOCAL_LLM_MODEL,
        "summary": summary_insight.content if summary_insight else "No summary available.",
        "key_points": key_points,
        "speakers_count": len(speakers),
        "decisions_count": decisions_count,
        "actions_count": actions_count,
        "recording_sha256": recording.sha256_hash if recording else None,
        "recording_size_mb": round((recording.file_size_bytes or 0) / (1024*1024), 2) if recording else 0.0
    }

# ==============================================================================
# 7. TRANSCRIPT VIEWER & LAYER PRESERVATION
# ==============================================================================
@router.get("/{meeting_id}/transcript")
def get_meeting_transcript(
    meeting_id: str,
    view: Optional[str] = "enhanced",
    db: Session = Depends(get_db)
):
    """
    Return aligned speaker-wise transcript turns (Layer 4) with source references.
    Views:
    1. 'enhanced' (default): Contextually corrected transcript in the language that was spoken
    2. 'raw': Pure immutable Faster-Whisper ASR transcript for strict evidentiary audit
    3. 'hindi': Whole transcript in Hindi (Devanagari)
    4. 'english': Whole transcript in English
    Turns whose translation is not ready yet fall back to the spoken text ("translated": false).
    """
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    turns = db.query(SpeakerTranscript).filter(
        SpeakerTranscript.meeting_id == meeting_id
    ).order_by(SpeakerTranscript.start_time).all()

    speakers_map = {s.id: (s.display_name or s.speaker_label) for s in db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()}

    turns_list = []
    speaker_wise_consolidated: Dict[str, List[Dict[str, Any]]] = {}
    total_corrections = 0
    hinglish_ready = 0
    hindi_ready = 0
    english_ready = 0

    for t in turns:
        s_min = int(t.start_time // 60)
        s_sec = int(t.start_time % 60)
        e_min = int(t.end_time // 60)
        e_sec = int(t.end_time % 60)
        speaker_name = speakers_map.get(t.speaker_id, "Speaker")

        # Parse corrections metadata
        corrections = []
        if getattr(t, "correction_notes", None):
            try:
                corrections = json.loads(t.correction_notes)
            except Exception:
                corrections = []
        total_corrections += len(corrections)

        raw_text = getattr(t, "raw_text", None) or t.text
        enhanced_text = getattr(t, "enhanced_text", None) or t.text
        # A human-corrected turn (Layer 6) always shows the corrected text
        spoken_text = t.text if (t.layer == 6 and t.text) else (enhanced_text or t.text)
        text_hi = getattr(t, "text_hi", None) or None
        text_en = getattr(t, "text_en", None) or None
        text_hinglish = getattr(t, "text_hinglish", None) or None
        translated = True
        if view == "raw":
            display_text = raw_text
        elif view == "hindi":
            display_text, translated = (text_hi, True) if text_hi else (spoken_text, False)
        elif view == "english":
            display_text, translated = (text_en, True) if text_en else (spoken_text, False)
        elif view == "hinglish":
            display_text, translated = (text_hinglish, True) if text_hinglish else (spoken_text, False)
        else:
            display_text = spoken_text
        if text_hinglish:
            hinglish_ready += 1
        if text_hi:
            hindi_ready += 1
        if text_en:
            english_ready += 1

        turn_data = {
            "id": t.id,
            "speaker_id": t.speaker_id,
            "speaker_name": speaker_name,
            "transcript_segment_id": t.transcript_segment_id,
            "start_time": t.start_time,
            "end_time": t.end_time,
            "timestamp_display": f"{s_min:02d}:{s_sec:02d} - {e_min:02d}:{e_sec:02d}",
            "text": display_text,
            "spoken_text": spoken_text,
            "raw_text": raw_text,
            "enhanced_text": enhanced_text,
            "text_hi": text_hi,
            "text_en": text_en,
            "text_hinglish": text_hinglish,
            "translated": translated,
            "is_enhanced": bool(getattr(t, "is_enhanced", False)),
            "corrections": corrections,
            "layer": t.layer
        }
        turns_list.append(turn_data)

        if speaker_name not in speaker_wise_consolidated:
            speaker_wise_consolidated[speaker_name] = []
        speaker_wise_consolidated[speaker_name].append({
            "id": t.id,
            "start_time": t.start_time,
            "end_time": t.end_time,
            "timestamp_display": turn_data["timestamp_display"],
            "text": display_text,
            "spoken_text": spoken_text,
            "raw_text": raw_text,
            "enhanced_text": enhanced_text,
            "text_hi": text_hi,
            "text_en": text_en,
            "text_hinglish": text_hinglish,
            "translated": translated,
            "is_enhanced": bool(getattr(t, "is_enhanced", False)),
            "corrections": corrections,
            "transcript_segment_id": t.transcript_segment_id,
            "layer": t.layer
        })

    return {
        "turns": turns_list,
        "chronological_turns": turns_list,
        "speaker_wise_consolidated": speaker_wise_consolidated,
        "total_turns": len(turns_list),
        "active_view": view,
        "total_corrections": total_corrections,
        "has_enhanced_transcript": any(t.get("is_enhanced") for t in turns_list),
        "translation": _translation_state(meeting, meeting_id, len(turns_list), hindi_ready, english_ready, hinglish_ready)
    }


def _translation_state(meeting, meeting_id: str, total: int, hindi_ready: int, english_ready: int, hinglish_ready: int = 0) -> Dict[str, Any]:
    """Progress of the Hinglish + Hindi + English transcript generation for the transcript screen."""
    running = meeting_pipeline.is_translation_running(meeting_id)
    status = (getattr(meeting, "translation_status", None) or "NOT_STARTED") if meeting else "NOT_STARTED"
    if running:
        status = "RUNNING"
    elif status == "RUNNING":
        # Marked running in the database but no worker alive: the app was closed mid-way
        status = "PARTIAL" if (hindi_ready or english_ready or hinglish_ready) else "NOT_STARTED"
    if total and hindi_ready >= total and english_ready >= total and hinglish_ready >= total and not running:
        status = "COMPLETED"
    elif status == "COMPLETED" and total and (hindi_ready < total or english_ready < total or hinglish_ready < total) and not running:
        status = "PARTIAL"
    return {
        "status": status,
        "running": running,
        "total_turns": total,
        "hinglish_ready": hinglish_ready,
        "hindi_ready": hindi_ready,
        "english_ready": english_ready
    }


@router.post("/{meeting_id}/translate")
def translate_meeting_transcript(meeting_id: str, force: bool = False, db: Session = Depends(get_db)):
    """
    Generate (or finish generating) the Hindi and English transcripts with the local model.
    Runs in the background; poll GET /{meeting_id}/transcript for progress.
    force=true discards existing translations and regenerates all of them.
    """
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    if not db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).first():
        raise HTTPException(status_code=409, detail="This meeting has no transcript yet.")

    started = meeting_pipeline.start_transcript_translation(meeting_id, force=force)
    return {"status": "RUNNING" if started else "ALREADY_RUNNING", "meeting_id": meeting_id}

@router.get("/{meeting_id}/lineage")
def get_meeting_lineage(meeting_id: str, db: Session = Depends(get_db)):
    """
    Data-Lineage Debug View: Returns granular segment audit records for each speech chunk.
    Enforces that raw_whisper_text is immutable and verifiable at every stage.
    """
    lineages = db.query(SegmentDataLineage).filter(
        SegmentDataLineage.meeting_id == meeting_id
    ).order_by(SegmentDataLineage.audio_start).all()

    return {
        "meeting_id": meeting_id,
        "total_segments": len(lineages),
        "segments": [
            {
                "id": l.id,
                "segment_id": l.segment_id,
                "audio_start": l.audio_start,
                "audio_end": l.audio_end,
                "speaker_cluster_id": l.speaker_cluster_id,
                "raw_whisper_text": l.raw_whisper_text,
                "normalized_text": l.normalized_text,
                "display_text": l.display_text,
                "qwen3_generated_text": l.qwen3_generated_text,
                "processing_stage": l.processing_stage,
                "explanation": l.explanation,
                "created_at": l.created_at.isoformat() if l.created_at else None
            }
            for l in lineages
        ]
    }

@router.post("/{meeting_id}/transcript/edit")
def edit_transcript_turn(meeting_id: str, req: EditTranscriptTurnRequest, db: Session = Depends(get_db)):
    """
    User edit to a transcript turn (Layer 6).
    Modifies the displayed turn text while keeping the underlying raw Whisper transcript intact.
    Logs audit event.
    """
    turn = db.query(SpeakerTranscript).filter(
        SpeakerTranscript.id == req.turn_id,
        SpeakerTranscript.meeting_id == meeting_id
    ).first()
    if not turn:
        raise HTTPException(status_code=404, detail="Transcript turn not found.")

    old_text = turn.text
    old_speaker_id = turn.speaker_id
    turn.text = req.new_text.strip()
    turn.layer = 6  # Layer 6 indicates human-corrected transcript

    if req.speaker_id and req.speaker_id != old_speaker_id:
        target_speaker = db.query(Speaker).filter(
            Speaker.id == req.speaker_id,
            Speaker.meeting_id == meeting_id
        ).first()
        if not target_speaker:
            raise HTTPException(status_code=404, detail="Target speaker not found.")
        turn.speaker_id = target_speaker.id

        # Keep speaker metrics in sync with reassigned turn
        meeting_speakers = db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()
        all_turns = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).all()
        for spk in meeting_speakers:
            spk_turns = [t for t in all_turns if t.speaker_id == spk.id]
            spk.turn_count = len(spk_turns)
            spk.speaking_time_seconds = round(sum(max(0.0, (t.end_time or 0.0) - (t.start_time or 0.0)) for t in spk_turns), 2)
            if spk_turns:
                spk.first_appearance_seconds = min(t.start_time or 0.0 for t in spk_turns)
                spk.last_appearance_seconds = max(t.end_time or 0.0 for t in spk_turns)

    # The Hinglish/Hindi/English versions were made from the old wording: drop them so they are
    # regenerated from the corrected text (Transcript tab -> Generate translation).
    if turn.text != old_text and (turn.text_hi or turn.text_en or getattr(turn, "text_hinglish", None)):
        turn.text_hi = None
        turn.text_en = None
        turn.text_hinglish = None
        meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
        if meeting and meeting.translation_status == "COMPLETED":
            meeting.translation_status = "PARTIAL"
    db.commit()

    AuditService.log_event(
        db,
        event_type="TRANSCRIPT_EDITED",
        description=f"Transcript turn edited by {req.operator_name}.",
        meeting_id=meeting_id,
        operator=req.operator_name,
        metadata={"old_text": old_text, "new_text": req.new_text, "speaker_id": turn.speaker_id}
    )

    return {"status": "SUCCESS", "turn_id": turn.id, "updated_text": turn.text, "speaker_id": turn.speaker_id}

# ==============================================================================
# 8. SPEAKER ANALYSIS & NAMING
# ==============================================================================
@router.get("/{meeting_id}/speakers")
def get_meeting_speakers(meeting_id: str, db: Session = Depends(get_db)):
    """Return metrics for each identified speaker"""
    speakers = db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()
    total_time = sum(s.speaking_time_seconds for s in speakers) or 1.0

    res = []
    for s in speakers:
        share_pct = round((s.speaking_time_seconds / total_time) * 100, 1)
        res.append({
            "id": s.id,
            "speaker_label": s.speaker_label,
            "display_name": s.display_name or s.speaker_label,
            "speaker_cluster_id": s.speaker_cluster_id,
            "verification_status": s.verification_status or ("VERIFIED" if s.display_name and s.display_name != s.speaker_label else "DIARIZED"),
            "confidence": s.confidence if s.confidence is not None else 1.0,
            "is_verified": bool(s.display_name and s.display_name != s.speaker_label),
            "speaking_time_seconds": s.speaking_time_seconds,
            "speaking_time_formatted": f"{int(s.speaking_time_seconds // 60)}m {int(s.speaking_time_seconds % 60)}s",
            "turn_count": s.turn_count,
            "share_percentage": share_pct,
            "first_appearance": f"{int(s.first_appearance_seconds // 60):02d}:{int(s.first_appearance_seconds % 60):02d}",
            "last_appearance": f"{int(s.last_appearance_seconds // 60):02d}:{int(s.last_appearance_seconds % 60):02d}"
        })
    return {"speakers": res}

@router.post("/{meeting_id}/speakers/{speaker_id}")
def update_speaker_name(meeting_id: str, speaker_id: str, req: UpdateSpeakerNameRequest, db: Session = Depends(get_db)):
    """Assign human verified name to Speaker A, Speaker B, etc."""
    spk = db.query(Speaker).filter(Speaker.id == speaker_id, Speaker.meeting_id == meeting_id).first()
    if not spk:
        raise HTTPException(status_code=404, detail="Speaker not found.")

    old_name = spk.display_name
    spk.display_name = req.display_name.strip()
    spk.verification_status = "VERIFIED"
    db.commit()

    AuditService.log_event(
        db,
        event_type="SPEAKER_RENAMED",
        description=f"Speaker '{spk.speaker_label}' renamed from '{old_name}' to '{spk.display_name}'.",
        meeting_id=meeting_id
    )

    return {"status": "SUCCESS", "speaker_id": speaker_id, "display_name": spk.display_name}

# ==============================================================================
# 9. MINUTES OF MEETING (MoM)
# ==============================================================================
@router.get("/{meeting_id}/minutes")
def get_meeting_minutes(meeting_id: str, db: Session = Depends(get_db)):
    minutes = db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).first()
    if not minutes:
        raise HTTPException(status_code=404, detail="Minutes not generated yet.")

    return {
        "title": minutes.title,
        "meeting_date": minutes.meeting_date.isoformat() if minutes.meeting_date else None,
        "location": minutes.location,
        "formal_mom_markdown": minutes.formal_mom_markdown,
        "status": minutes.status,
        "version": minutes.version,
        "approved_by": minutes.approved_by,
        "approved_at": minutes.approved_at.isoformat() if minutes.approved_at else None
    }

@router.put("/{meeting_id}/minutes")
def update_meeting_minutes(meeting_id: str, req: UpdateMinutesRequest, db: Session = Depends(get_db)):
    minutes = db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).first()
    if not minutes:
        raise HTTPException(status_code=404, detail="Minutes not found.")

    minutes.formal_mom_markdown = req.formal_mom_markdown
    minutes.status = req.status
    minutes.version += 1
    if req.approved_by:
        minutes.approved_by = req.approved_by
        minutes.approved_at = datetime.utcnow()
    db.commit()

    AuditService.log_event(
        db,
        event_type="MINUTES_UPDATED",
        description=f"Meeting minutes updated to version {minutes.version} (Status: {minutes.status}).",
        meeting_id=meeting_id
    )

    return {"status": "SUCCESS", "version": minutes.version, "mom_status": minutes.status}

# ==============================================================================
# 10. TRANSCRIPT Q&A (Offline Qwen3 Engine)
# ==============================================================================
@router.post("/{meeting_id}/qa")
def ask_meeting_qa(meeting_id: str, req: QARequest, db: Session = Depends(get_db)):
    """Perform Question-Answering strictly over the target meeting transcript"""
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail=f"Meeting '{meeting_id}' not found.")

    turns = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).order_by(SpeakerTranscript.start_time).all()
    speakers_map = {s.id: (s.display_name or s.speaker_label) for s in db.query(Speaker).filter(Speaker.meeting_id == meeting_id).all()}

    if turns:
        turns_dicts = [
            {
                "speaker_label": speakers_map.get(t.speaker_id, "Speaker"),
                "start": t.start_time,
                "end": t.end_time,
                "text": t.text
            } for t in turns
        ]
    else:
        asr_segs = db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == meeting_id).order_by(TranscriptSegment.start_time).all()
        turns_dicts = [
            {
                "speaker_label": "Speaker",
                "start": s.start_time,
                "end": s.end_time,
                "text": s.text
            } for s in asr_segs
        ]

    meeting_meta = {
        "meeting_id": meeting.id,
        "title": meeting.title or "Meeting",
        "department": meeting.department or "General",
        "date": meeting.scheduled_date.strftime("%d %b %Y") if meeting.scheduled_date else "",
        "duration_seconds": meeting.duration_seconds or 0.0
    }

    answer_data = local_llm_service.answer_transcript_question(
        question=req.question,
        speaker_turns=turns_dicts,
        meeting_metadata=meeting_meta
    )

    return answer_data

# ==============================================================================
# 11. LIST MEETINGS & SECURE DELETION
# ==============================================================================
@router.get("")
def list_meetings(
    status: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """Retrieve all historical meetings with summary counts"""
    q = db.query(Meeting).order_by(Meeting.created_at.desc())
    if status:
        q = q.filter(Meeting.status == status)

    meetings = q.limit(limit).all()
    res = []
    for m in meetings:
        spk_count = db.query(Speaker).filter(Speaker.meeting_id == m.id).count()
        dec_count = db.query(Decision).filter(Decision.meeting_id == m.id).count()
        act_count = db.query(ActionItem).filter(ActionItem.meeting_id == m.id).count()
        res.append({
            "id": m.id,
            "title": m.title,
            "department": m.department,
            "date": m.scheduled_date.strftime("%d %b %Y, %H:%M") if m.scheduled_date else "",
            "duration_seconds": m.duration_seconds,
            "duration_formatted": f"{int(m.duration_seconds // 60)}m {int(m.duration_seconds % 60)}s",
            "status": m.status,
            "model_profile": m.model_profile,
            "ai_engine": m.ai_engine or "QWEN3",
            "llm_model": m.llm_model or LOCAL_LLM_MODEL,
            "ai_model_family": getattr(m, "ai_model_family", None) or "Qwen3",
            "ai_model_tag": getattr(m, "ai_model_tag", None) or LOCAL_LLM_MODEL,
            "speakers_count": spk_count,
            "decisions_count": dec_count,
            "actions_count": act_count
        })

    return {"meetings": res, "total": len(res)}

@router.get("/{meeting_id}/deletion_preview")
def get_deletion_preview(meeting_id: str, db: Session = Depends(get_db)):
    """
    Review items before permanent deletion:
    Returns flat keys for UI and nested keys for backwards compatibility.
    Guarantees zero undefined values in JavaScript frontend.
    """
    from app.database.schema import (
        Export, TranscriptSegment, MeetingMinutes,
        ProcessingRun, AudioQualityReport, AsrRunAudit, QwenRetryAttempt
    )
    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail=f"Meeting '{meeting_id}' not found.")

    recording = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
    wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
    if not wav_path.exists() and recording and recording.file_path:
        alt_path = Path(recording.file_path)
        if alt_path.exists():
            wav_path = alt_path

    audio_exists = wav_path.exists()
    audio_size = wav_path.stat().st_size if audio_exists else (recording.file_size_bytes if recording else 0)

    # Format human-friendly audio size
    if audio_size >= 1024 * 1024:
        size_formatted = f"{audio_size / (1024 * 1024):.2f} MB"
    elif audio_size >= 1024:
        size_formatted = f"{audio_size / 1024:.1f} KB"
    elif audio_size > 0:
        size_formatted = f"{audio_size} bytes"
    else:
        size_formatted = "0 bytes"

    # Transcripts & Segments
    turns_count = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).count()
    raw_segments_count = db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == meeting_id).count()
    tr = db.query(Transcript).filter(Transcript.meeting_id == meeting_id).first()
    enhanced_present = bool(tr and tr.enhanced_text and len(tr.enhanced_text.strip()) > 0)

    # AI Insights
    dec_count = db.query(Decision).filter(Decision.meeting_id == meeting_id).count()
    act_count = db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).count()
    dl_count = db.query(Deadline).filter(Deadline.meeting_id == meeting_id).count()
    ins_count = db.query(AiInsight).filter(AiInsight.meeting_id == meeting_id).count()

    # MoM
    mom_record = db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).first()
    mom_status = mom_record.status if mom_record else "None"
    mom_present = bool(mom_record and (getattr(mom_record, 'formal_mom_markdown', None) or getattr(mom_record, 'discussion_summary', None)))

    # Exports
    exports_records = db.query(Export).filter(Export.meeting_id == meeting_id).all()
    exports_list = []
    for exp in exports_records:
        p = Path(exp.file_path) if exp.file_path else None
        exports_list.append({
            "id": exp.id,
            "export_type": exp.export_type or "Unknown",
            "file_name": p.name if p else "Unnamed Export",
            "file_path": str(p) if p else "",
            "size_bytes": exp.file_size_bytes or 0,
            "exists": p.exists() if (p and p.exists()) else False
        })

    return {
        "status": "SUCCESS",
        "meeting_id": meeting.id,
        "title": meeting.title or "Untitled Meeting",
        "department": meeting.department or "General Administration",
        "scheduled_date": meeting.scheduled_date.isoformat() if meeting.scheduled_date else "Not specified",
        "duration_seconds": meeting.duration_seconds or 0.0,
        "audio_file": {
            "path": str(wav_path) if audio_exists else "None / Not on disk",
            "exists": audio_exists,
            "size_bytes": audio_size,
            "size_formatted": size_formatted,
            "sha256": recording.sha256_hash if (recording and recording.sha256_hash) else "Not calculated"
        },
        "raw_segments_count": raw_segments_count,
        "transcripts_count": turns_count,
        "enhanced_transcript_present": enhanced_present,
        "ai_insights_count": ins_count,
        "decisions_count": dec_count,
        "actions_count": act_count,
        "deadlines_count": dl_count,
        "mom_status": mom_status,
        "mom_present": mom_present,
        "exports_count": len(exports_list),
        "exports": exports_list,
        # Legacy/nested keys for backward compatibility
        "meeting": {
            "id": meeting.id,
            "title": meeting.title or "Untitled Meeting",
            "department": meeting.department or "General Administration",
            "scheduled_date": meeting.scheduled_date.isoformat() if meeting.scheduled_date else None,
            "duration_seconds": meeting.duration_seconds or 0.0
        },
        "audio": {
            "file_path": str(wav_path),
            "exists": audio_exists,
            "size_bytes": audio_size,
            "sha256": recording.sha256_hash if recording else None
        },
        "transcript": {
            "speaker_turns_count": turns_count,
            "raw_segments_count": raw_segments_count
        },
        "ai_results": {
            "decisions_count": dec_count,
            "action_items_count": act_count,
            "deadlines_count": dl_count,
            "insights_count": ins_count
        }
    }

@router.post("/{meeting_id}/secure_delete")
@router.delete("/{meeting_id}/secure_delete")
def secure_delete_meeting(meeting_id: str, req: Optional[SecureDeleteRequest] = None, db: Session = Depends(get_db)):
    """
    Permanent deletion workflow with explicit confirmation:
    - Atomically purges database records across all child tables to prevent foreign key errors.
    - If database deletion fails, rolls back completely without partial state or deleted files.
    - Deletes physical audio and export files according to chosen scope, safely handling missing files.
    - Prevents accidental deletion of files shared by other meetings or located outside storage.
    - Persists permanent institutional deletion audit log.
    """
    from app.database.schema import (
        Export, ProcessingRun, AudioQualityReport, AsrRunAudit, QwenRetryAttempt,
        ProcessingJob, SegmentDataLineage, MeetingMinutes, AiSource, AiInsight,
        Deadline, ActionItem, Decision, Topic, SpeakerTranscript, SpeakerSegment,
        Speaker, TranscriptSegment, Transcript, AudioSegment, Recording
    )
    import logging
    logger = logging.getLogger("sabhaai.secure_delete")

    if req is None:
        req = SecureDeleteRequest(confirmation=True)

    if not req.confirmation:
        raise HTTPException(
            status_code=400,
            detail="Mandatory authorization required: Please check the authorization box before deleting."
        )

    # Reconcile compatibility flags
    if req.delete_associated_files is not None:
        req.delete_audio = req.delete_associated_files
        req.delete_exports = req.delete_associated_files
    if req.delete_from_db is not None:
        req.delete_database_records = req.delete_from_db

    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if not meeting:
        raise HTTPException(status_code=404, detail=f"Meeting '{meeting_id}' not found.")

    m_title = meeting.title or "Untitled Meeting"
    deletion_timestamp = datetime.utcnow()

    # Determine scope label
    if req.delete_audio or req.delete_exports:
        scope_label = "Database records + Physical disk files" if req.delete_database_records else "Physical disk files only"
    else:
        scope_label = "Database records only"

    deleted_files = []
    missing_files = []
    preserved_files = []
    files_to_delete_on_disk = []

    # 1. Resolve physical audio path
    if req.delete_audio:
        recordings = db.query(Recording).filter(Recording.meeting_id == meeting_id).all()
        candidate_paths = [RECORDINGS_DIR / f"{meeting_id}.wav"]
        for r in recordings:
            if r.file_path:
                candidate_paths.append(Path(r.file_path))

        seen_paths = set()
        for p in candidate_paths:
            path_str = str(p)
            if path_str in seen_paths:
                continue
            seen_paths.add(path_str)

            if not p.exists():
                missing_files.append(path_str)
                continue

            # Security: ensure file resides inside STORAGE_DIR
            try:
                resolved_p = p.resolve()
                storage_resolved = STORAGE_DIR.resolve()
                is_safe_storage = storage_resolved in resolved_p.parents or resolved_p == storage_resolved
            except Exception:
                is_safe_storage = False

            # Safeguard: do not delete if another meeting also references this audio file
            other_refs = db.query(Recording).filter(
                Recording.file_path == path_str,
                Recording.meeting_id != meeting_id
            ).count()

            if is_safe_storage and other_refs == 0:
                files_to_delete_on_disk.append(p)
            elif other_refs > 0:
                preserved_files.append(path_str)
                logger.info(f"[SecureDelete] Preserved audio '{path_str}' - referenced by {other_refs} other meeting(s).")

    # 2. Resolve export files paths
    if req.delete_exports:
        exports_records = db.query(Export).filter(Export.meeting_id == meeting_id).all()
        for exp in exports_records:
            if exp.file_path:
                p = Path(exp.file_path)
                path_str = str(p)
                if not p.exists():
                    missing_files.append(path_str)
                    continue

                try:
                    resolved_p = p.resolve()
                    is_safe_storage = STORAGE_DIR.resolve() in resolved_p.parents
                except Exception:
                    is_safe_storage = False

                other_exp_refs = db.query(Export).filter(
                    Export.file_path == path_str,
                    Export.meeting_id != meeting_id
                ).count()

                if is_safe_storage and other_exp_refs == 0:
                    files_to_delete_on_disk.append(p)
                elif other_exp_refs > 0:
                    preserved_files.append(path_str)
                    logger.info(f"[SecureDelete] Preserved export '{path_str}' - referenced by {other_exp_refs} other meeting(s).")

    # 3. Transaction-safe database purge
    if req.delete_database_records:
        try:
            # Explicit child-record deletion in strict dependency order to guarantee zero foreign key integrity errors
            db.query(ProcessingRun).filter(ProcessingRun.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(AudioQualityReport).filter(AudioQualityReport.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(AsrRunAudit).filter(AsrRunAudit.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(QwenRetryAttempt).filter(QwenRetryAttempt.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(ProcessingJob).filter(ProcessingJob.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(SegmentDataLineage).filter(SegmentDataLineage.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(Export).filter(Export.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(AiSource).filter(AiSource.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(AiInsight).filter(AiInsight.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(Deadline).filter(Deadline.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(ActionItem).filter(ActionItem.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(Decision).filter(Decision.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(Topic).filter(Topic.meeting_id == meeting_id).delete(synchronize_session=False)

            # Dependent transcript turns before transcript segments
            db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(SpeakerSegment).filter(SpeakerSegment.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(Speaker).filter(Speaker.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == meeting_id).delete(synchronize_session=False)
            db.query(Transcript).filter(Transcript.meeting_id == meeting_id).delete(synchronize_session=False)

            # Recordings and child audio segments
            recs = db.query(Recording).filter(Recording.meeting_id == meeting_id).all()
            for r in recs:
                db.query(AudioSegment).filter(AudioSegment.recording_id == r.id).delete(synchronize_session=False)
                db.delete(r)

            # Meeting row itself
            db.delete(meeting)

            # Record permanent institutional audit log within the same atomic commit
            AuditService.log_event(
                db,
                event_type="MEETING_DELETED",
                description=f"Meeting '{m_title}' ({meeting_id}) securely deleted by {req.operator}.",
                operator=req.operator,
                meeting_id=meeting_id,
                metadata={
                    "meeting_title": m_title,
                    "deletion_timestamp": deletion_timestamp.isoformat(),
                    "operator": req.operator,
                    "scope": scope_label,
                    "delete_audio": req.delete_audio,
                    "delete_exports": req.delete_exports,
                    "delete_database_records": req.delete_database_records,
                    "files_to_delete": [str(f) for f in files_to_delete_on_disk],
                    "deleted_files_count": len(files_to_delete_on_disk),
                    "missing_files": missing_files,
                    "preserved_files": preserved_files,
                    "success": True
                }
            )

            db.commit()
            logger.info(f"[SecureDelete] Database records for meeting '{meeting_id}' purged successfully.")
        except Exception as e:
            db.rollback()
            logger.error(f"[SecureDelete] Database deletion transaction failed for {meeting_id}: {e}", exc_info=True)
            # Log failure to audit log in separate transaction
            try:
                AuditService.log_event(
                    db,
                    event_type="MEETING_DELETION_FAILED",
                    description=f"Deletion attempt for meeting '{m_title}' ({meeting_id}) failed: {str(e)}",
                    operator=req.operator,
                    meeting_id=meeting_id,
                    metadata={"error": str(e), "timestamp": deletion_timestamp.isoformat()}
                )
                db.commit()
            except Exception:
                db.rollback()

            raise HTTPException(
                status_code=500,
                detail=f"Database deletion transaction failed: {str(e)}"
            )

    # 4. Remove physical disk files only after database commit succeeds
    for file_path in files_to_delete_on_disk:
        try:
            if file_path.exists():
                SecurityManager.secure_delete_file(file_path)
                deleted_files.append(str(file_path))
        except Exception as fe:
            logger.warning(f"[SecureDelete] Non-fatal notice removing file '{file_path}': {fe}")

    return {
        "status": "SECURELY_DELETED",
        "meeting_id": meeting_id,
        "meeting_title": m_title,
        "scope": scope_label,
        "files_deleted_count": len(deleted_files),
        "deleted_files_count": len(deleted_files),
        "deleted_files": deleted_files,
        "missing_files": missing_files,
        "preserved_files": preserved_files,
        "database_records_deleted": req.delete_database_records,
        "audit_event": "MEETING_DELETED",
        "timestamp": deletion_timestamp.isoformat()
    }

@router.delete("/{meeting_id}")
def delete_meeting(meeting_id: str, db: Session = Depends(get_db)):
    """Secure deletion workflow with audit record (backward-compatible)"""
    return secure_delete_meeting(
        meeting_id=meeting_id,
        req=SecureDeleteRequest(confirmation=True),
        db=db
    )

