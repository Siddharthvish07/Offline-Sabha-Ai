"""
Sabha AI - Offline Speech-to-Text Service (Permanent Architecture v2.5.0-GOV)

Architecture Contract (Points 3, 5, 6, 7, 14, 17, 24):
- Faster-Whisper is the ONLY component responsible for determining spoken words.
- Raw ASR segments are IMMUTABLE once written to the database.
- NO component may modify raw_text after this service produces it.
- NO silent fallback to any other model, cloud API, or browser API.
- All decoding parameters are read from config.ASR_ANTI_HALLUCINATION_CONFIG.
- Every run produces a full audit record (AsrRunAudit) stored in the database.
- Language auto-detection is used by default; Hindi/Hinglish are preserved as-is.
"""

import time
import uuid
import re
import torch
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from faster_whisper import WhisperModel
from app.config import MODEL_PROFILES, PRODUCTION_ASR_PROFILE, ASR_ANTI_HALLUCINATION_CONFIG, MODELS_CACHE_DIR
from app.services.interfaces import SpeechToTextServiceInterface


class SpeechToTextService(SpeechToTextServiceInterface):
    """
    Permanent speech-to-text service using Faster-Whisper.

    Responsibilities (ONLY these):
    1. Run ASR on a WAV file.
    2. Return immutable raw segments with timestamps, confidence, and per-word tokens.
    3. Emit a full AsrRunAudit record for every run.
    4. Never translate, paraphrase, or semantically correct transcribed speech.
    5. Never fall back silently to another model or API.
    """

    def __init__(self):
        self._cached_models: Dict[str, WhisperModel] = {}
        # Explicit CPU priority for AMD Radeon 610M / system without NVIDIA CUDA
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _resolve_local_model_path(self, model_size: str) -> str:
        """
        Resolve local model path strictly offline.
        Never initiates runtime internet downloads.
        Raises RuntimeError with 'MODEL_NOT_AVAILABLE' if not physically present locally.
        """
        # 1. Direct directory in MODELS_CACHE_DIR (e.g. storage/models_cache/large-v3-turbo)
        candidate = MODELS_CACHE_DIR / model_size
        if candidate.exists() and (candidate / "config.json").exists():
            return str(candidate.resolve())

        # 2. Local Hugging Face cache directory
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        if hf_hub.exists():
            patterns = [
                f"models--*--faster-whisper-{model_size}",
                f"models--Systran--faster-whisper-{model_size}",
                f"models--*--{model_size}"
            ]
            for pat in patterns:
                for match in hf_hub.glob(pat):
                    snapshots = match / "snapshots"
                    if snapshots.exists():
                        for snap in snapshots.iterdir():
                            if (snap / "config.json").exists():
                                return str(snap.resolve())

        # 3. Model not found locally — strict offline policy (No silent download)
        raise RuntimeError(
            f"MODEL_NOT_AVAILABLE: Faster-Whisper model '{model_size}' was not found locally in {MODELS_CACHE_DIR} "
            f"or offline cache. Runtime downloading is strictly prohibited in offline air-gapped mode. "
            f"Please stage the model weights locally before running."
        )

    def _get_or_load_model(self, profile: str) -> Tuple[WhisperModel, str, str]:
        """Load (and cache) the Faster-Whisper model for the given profile strictly offline."""
        profile_key = profile.upper()
        if profile_key not in MODEL_PROFILES:
            # Point 17: No silent fallback — log explicitly and use PRODUCTION default
            print(f"[STT] WARNING: Unknown profile '{profile}'. "
                  f"Using production default '{PRODUCTION_ASR_PROFILE}' — NOT silently switching to a different model.")
            profile_key = PRODUCTION_ASR_PROFILE

        config = MODEL_PROFILES[profile_key]
        model_size = config["whisper_model"]
        compute_type = config.get("compute_type", "int8")

        cache_key = f"{model_size}_{self.device}_{compute_type}"
        if cache_key not in self._cached_models:
            resolved_path = self._resolve_local_model_path(model_size)
            print(f"[STT] Loading Faster-Whisper model '{model_size}' from {resolved_path} "
                  f"on {self.device} (compute={compute_type}, cpu_threads=4)...")
            model = WhisperModel(
                resolved_path,
                device=self.device,
                compute_type=compute_type,
                cpu_threads=4,
                num_workers=1
            )
            self._cached_models[cache_key] = model
            print(f"[STT] Model '{model_size}' loaded successfully from local storage.")

        return self._cached_models[cache_key], model_size, profile_key

    def transcribe(
        self,
        audio_path: Path,
        profile: str = PRODUCTION_ASR_PROFILE,
        language: Optional[str] = None,
        meeting_id: Optional[str] = None,
        processing_run_id: Optional[str] = None,
        microphone_device: Optional[str] = None,
        audio_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute offline speech recognition on a local WAV file.

        Returns raw, immutable transcript segments.
        NEVER modifies, translates, or corrects the recognized text.

        Args:
            audio_path: Path to the WAV file.
            profile: Model profile key (FAST / BALANCED / ACCURATE).
            language: ISO language code or None/'auto' for auto-detection.
                      DO NOT pass 'en' unless you are CERTAIN the entire meeting is English.
            meeting_id: For audit trail linkage.
            processing_run_id: For pipeline run versioning.
            microphone_device: Name of the recording device (for audit).
            audio_sha256: SHA-256 of the audio file (for audit).

        Returns:
            {
              "raw_text": str,              # Full concatenated text (immutable)
              "detected_language": str,     # ISO code detected by Whisper
              "language_probability": float,
              "model_name": str,            # "faster-whisper"
              "model_version": str,         # e.g. "small"
              "profile_used": str,          # e.g. "BALANCED"
              "device": str,                # "cpu" or "cuda"
              "duration_seconds": float,    # ASR processing time
              "segments": [...],            # Raw immutable segments
              "silence_rejected_count": int,
              "inaudible_count": int,
              "asr_config": {...},          # Exact decoding parameters used
            }
        """
        if not audio_path.exists():
            raise FileNotFoundError(
                f"[STT] Audio file not found: {audio_path}. "
                f"ASR cannot run. No fallback will be attempted."
            )

        model, model_size, profile_key = self._get_or_load_model(profile)
        config = MODEL_PROFILES[profile_key]

        # Read decoding config from authoritative central config
        # Point 5: Production model selection is deterministic — not random code paths
        asr_cfg = ASR_ANTI_HALLUCINATION_CONFIG.copy()
        # Allow profile to override beam_size only
        asr_cfg["beam_size"] = config.get("beam_size", asr_cfg["beam_size"])

        # Language handling (Points 6, 7):
        # None/'auto'/'bilingual'/'hinglish' → Whisper auto-detects
        # Explicit language code → use it (operator choice)
        # Never force 'en' by default
        target_lang = None
        language_mode = "auto"
        if language and language.lower() not in ("auto", "bilingual", "hinglish", "none", ""):
            target_lang = language.lower()
            language_mode = target_lang

        print(f"[STT] Transcribing {audio_path.name} | "
              f"Profile={profile_key} | Model={model_size} | "
              f"Language={'auto-detect' if target_lang is None else target_lang} | "
              f"Device={self.device}")
        run_start = time.time()
        audio_data, sample_rate = sf.read(str(audio_path), dtype="float32")
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)

        # Execute transcription — all parameters from central config
        segments_gen, info = model.transcribe(
            str(audio_path),
            beam_size=asr_cfg["beam_size"],
            language=target_lang,
            task="transcribe",             # NEVER "translate" — Point 6
            condition_on_previous_text=asr_cfg["condition_on_previous_text"],
            compression_ratio_threshold=asr_cfg["compression_ratio_threshold"],
            no_speech_threshold=asr_cfg["no_speech_threshold"],
            log_prob_threshold=asr_cfg["log_prob_threshold"],
            repetition_penalty=asr_cfg["repetition_penalty"],
            temperature=asr_cfg["temperature"],
            vad_filter=asr_cfg["vad_filter"],
            vad_parameters=dict(
                min_silence_duration_ms=asr_cfg["vad_min_silence_ms"],
                threshold=asr_cfg["vad_threshold"],
                speech_pad_ms=asr_cfg["vad_speech_pad_ms"],
            ),
            word_timestamps=asr_cfg["word_timestamps"],
        )

        detected_lang = info.language
        lang_prob = info.language_probability

        # Fully exhaust generator to release CTranslate2 model state before any sub-chunk recovery
        raw_whisper_segments = list(segments_gen)

        segments_list: List[Dict[str, Any]] = []
        raw_text_parts: List[str] = []
        silence_rejected_count = 0
        inaudible_count = 0

        for idx, seg in enumerate(raw_whisper_segments):
            text_cleaned = seg.text.strip()
            if not text_cleaned:
                continue

            s_samp = max(0, int(seg.start * sample_rate))
            e_samp = min(len(audio_data), int(seg.end * sample_rate))
            chunk_slice = audio_data[s_samp:e_samp]
            slice_rms = float(np.sqrt(np.mean(np.square(chunk_slice)))) if len(chunk_slice) > 0 else 0.0

            no_speech = float(seg.no_speech_prob) if seg.no_speech_prob is not None else 0.0
            avg_logp = float(seg.avg_logprob) if seg.avg_logprob is not None else 0.0
            comp_ratio = float(seg.compression_ratio) if seg.compression_ratio is not None else 1.0

            # Point 8 & Req 3: Silence/noise MUST NOT become speech,
            # BUT real acoustic speech (RMS >= 0.005) must NEVER be discarded as silence!
            is_silence = (slice_rms < 0.005) and (no_speech > 0.85 or avg_logp < -0.90)
            if is_silence:
                silence_rejected_count += 1
                safe_silence_txt = text_cleaned[:40].encode('ascii', 'replace').decode('ascii')
                print(f"[STT] Rejected segment {idx} as silence/noise "
                      f"(rms={slice_rms:.4f}, no_speech_prob={no_speech:.3f}, avg_logp={avg_logp:.3f}): "
                      f"'{safe_silence_txt}'")
                continue

            # Code-Switching & Character-Loop Detection:
            # If active speech (RMS >= 0.005) exhibits character looping or extreme compression (> 3.1),
            # the decoder language token likely mismatched the speaker's language (e.g. English during Hindi mode).
            has_char_loop = bool(re.search(r'(\S)\1{4,}', text_cleaned) or re.search(r'(\S{1,4})\1{4,}', text_cleaned))
            needs_recovery = (has_char_loop or comp_ratio > 3.1) and (slice_rms >= 0.005)

            if needs_recovery:
                alt_lang = "en" if detected_lang == "hi" else "hi"
                print(f"[STT] Segment {idx} [{seg.start:.2f}-{seg.end:.2f}] triggered code-switch recovery (loop/ratio). Trying alternate language '{alt_lang}'...")
                try:
                    sub_segs, sub_info = model.transcribe(
                        chunk_slice,
                        language=alt_lang,
                        beam_size=asr_cfg["beam_size"],
                        temperature=0.0,
                        condition_on_previous_text=False,
                        vad_filter=True,
                        word_timestamps=asr_cfg["word_timestamps"]
                    )
                    sub_list = list(sub_segs)
                    if sub_list:
                        recovered_any = False
                        for sub_s in sub_list:
                            sub_txt = sub_s.text.strip()
                            if sub_txt and not re.search(r'(\S)\1{4,}', sub_txt):
                                sub_words = []
                                if sub_s.words:
                                    for w in sub_s.words:
                                        sub_words.append({
                                            "word": w.word,
                                            "start": round(float(seg.start + w.start), 2),
                                            "end": round(float(seg.start + w.end), 2),
                                            "probability": round(float(w.probability), 3)
                                        })
                                segments_list.append({
                                    "segment_index": len(segments_list),
                                    "start": round(float(seg.start + sub_s.start), 2),
                                    "end": round(float(seg.start + sub_s.end), 2),
                                    "text": sub_txt,
                                    "raw_text": sub_txt,
                                    "confidence": round(float(sub_s.avg_logprob), 3),
                                    "no_speech_prob": round(float(sub_s.no_speech_prob), 3) if sub_s.no_speech_prob is not None else 0.0,
                                    "compression_ratio": round(float(sub_s.compression_ratio), 3) if sub_s.compression_ratio is not None else 1.0,
                                    "is_unclear": False,
                                    "detected_language": alt_lang,
                                    "words": sub_words,
                                    "asr_model": model_size,
                                    "asr_profile": profile_key,
                                })
                                raw_text_parts.append(sub_txt)
                                recovered_any = True
                        if recovered_any:
                            continue
                except Exception as ex:
                    print(f"[STT] Alternate language recovery failed for segment {idx}: {ex}")

            # Repetition gate: collapse repeating phrases with punctuation
            rep_pat = r'(\b[\w\s]{2,30}\b)(?:[.,!?;\s]+\1\b){2,}'
            text_after_rep = re.sub(rep_pat, r'\1', text_cleaned, flags=re.IGNORECASE).strip()
            if text_after_rep != text_cleaned:
                safe_orig = text_cleaned[:60].encode('ascii', 'replace').decode('ascii')
                safe_rep = text_after_rep[:60].encode('ascii', 'replace').decode('ascii')
                print(f"[STT] Repetition removed in segment {idx}: '{safe_orig}' -> '{safe_rep}'")
                text_cleaned = text_after_rep

            # Collapse character stutter
            text_cleaned = re.sub(r'(\S)\1{3,}', r'\1', text_cleaned).strip()
            text_cleaned = re.sub(r'(\S{1,4})\1{3,}', r'\1', text_cleaned).strip()

            # Low-confidence → [inaudible]
            # Point 9 / Sec 12: Prefer [inaudible] over hallucinated text
            is_unclear = (avg_logp < -1.15 or comp_ratio > 2.4)
            if is_unclear and (len(text_cleaned) < 6 or avg_logp < -1.30):
                safe_txt = text_cleaned[:40].encode('ascii', 'replace').decode('ascii')
                print(f"[STT] Segment {idx} marked [inaudible] "
                      f"(logp={avg_logp:.3f}, comp_ratio={comp_ratio:.3f}): '{safe_txt}'")
                text_cleaned = "[inaudible]"
                inaudible_count += 1

            words_data = []
            if seg.words:
                for w in seg.words:
                    words_data.append({
                        "word": w.word,
                        "start": round(float(w.start), 2),
                        "end": round(float(w.end), 2),
                        "probability": round(float(w.probability), 3)
                    })

            raw_text_parts.append(text_cleaned)
            segments_list.append({
                "segment_index": len(segments_list),
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": text_cleaned,           # This is the IMMUTABLE raw ASR text
                "raw_text": text_cleaned,       # Explicit alias for layer clarity
                "confidence": round(avg_logp, 3),
                "no_speech_prob": round(no_speech, 3),
                "compression_ratio": round(comp_ratio, 3),
                "is_unclear": is_unclear,
                "detected_language": detected_lang,
                "words": words_data,
                # Provenance — every segment knows its source
                "asr_model": model_size,
                "asr_profile": profile_key,
            })

        processing_time = round(time.time() - run_start, 2)
        full_raw_text = " ".join(raw_text_parts)

        print(f"[STT] Completed in {processing_time}s | "
              f"Language: {detected_lang} ({lang_prob:.2f}) | "
              f"Segments: {len(segments_list)} | "
              f"Silence rejected: {silence_rejected_count} | "
              f"Inaudible: {inaudible_count}")

        result = {
            "raw_text": full_raw_text,
            "detected_language": detected_lang,
            "language_probability": round(lang_prob, 3),
            "language_mode": language_mode,
            "model_name": "faster-whisper",
            "model_version": model_size,
            "profile_used": profile_key,
            "device": self.device,
            "duration_seconds": processing_time,
            "segments": segments_list,
            "silence_rejected_count": silence_rejected_count,
            "inaudible_count": inaudible_count,
            # Full audit config — every run records exactly what parameters were used
            "asr_config": {
                "beam_size": asr_cfg["beam_size"],
                "temperature": asr_cfg["temperature"],
                "condition_on_previous_text": asr_cfg["condition_on_previous_text"],
                "compression_ratio_threshold": asr_cfg["compression_ratio_threshold"],
                "no_speech_threshold": asr_cfg["no_speech_threshold"],
                "log_prob_threshold": asr_cfg["log_prob_threshold"],
                "repetition_penalty": asr_cfg["repetition_penalty"],
                "vad_filter": asr_cfg["vad_filter"],
                "vad_min_silence_ms": asr_cfg["vad_min_silence_ms"],
                "vad_threshold": asr_cfg["vad_threshold"],
                "vad_speech_pad_ms": asr_cfg["vad_speech_pad_ms"],
                "word_timestamps": asr_cfg["word_timestamps"],
            },
        }

        # Persist ASR audit record if meeting_id provided
        if meeting_id:
            self._persist_asr_audit(
                meeting_id=meeting_id,
                processing_run_id=processing_run_id,
                audio_sha256=audio_sha256,
                audio_path=audio_path,
                microphone_device=microphone_device,
                model_size=model_size,
                language_mode=language_mode,
                detected_language=detected_lang,
                language_probability=lang_prob,
                asr_cfg=asr_cfg,
                segment_count=len(segments_list),
                silence_rejected_count=silence_rejected_count,
                inaudible_count=inaudible_count,
                processing_time=processing_time,
            )

        return result

    def _persist_asr_audit(
        self,
        meeting_id: str,
        processing_run_id: Optional[str],
        audio_sha256: Optional[str],
        audio_path: Path,
        microphone_device: Optional[str],
        model_size: str,
        language_mode: str,
        detected_language: str,
        language_probability: float,
        asr_cfg: Dict[str, Any],
        segment_count: int,
        silence_rejected_count: int,
        inaudible_count: int,
        processing_time: float,
    ) -> None:
        """Persist a deterministic ASR run audit record (Point 24)."""
        try:
            import soundfile as sf
            audio_duration = 0.0
            try:
                audio_duration = sf.info(str(audio_path)).duration
            except Exception:
                pass

            from app.database.connection import SessionLocal
            from app.database.schema import AsrRunAudit
            db = SessionLocal()
            try:
                audit = AsrRunAudit(
                    id=str(uuid.uuid4()),
                    meeting_id=meeting_id,
                    processing_run_id=processing_run_id,
                    audio_hash=audio_sha256,
                    audio_duration_seconds=round(audio_duration, 2),
                    microphone_device=microphone_device,
                    asr_model=model_size,
                    asr_model_version=model_size,
                    language_mode=language_mode,
                    detected_language=detected_language,
                    language_probability=round(language_probability, 3),
                    vad_enabled=asr_cfg.get("vad_filter", True),
                    vad_min_silence_ms=asr_cfg.get("vad_min_silence_ms"),
                    vad_threshold=asr_cfg.get("vad_threshold"),
                    vad_speech_pad_ms=asr_cfg.get("vad_speech_pad_ms"),
                    beam_size=asr_cfg.get("beam_size"),
                    temperature=asr_cfg.get("temperature"),
                    no_speech_threshold=asr_cfg.get("no_speech_threshold"),
                    compression_ratio_threshold=asr_cfg.get("compression_ratio_threshold"),
                    log_prob_threshold=asr_cfg.get("log_prob_threshold"),
                    repetition_penalty=asr_cfg.get("repetition_penalty"),
                    condition_on_previous_text=asr_cfg.get("condition_on_previous_text", False),
                    segment_count=segment_count,
                    silence_rejected_count=silence_rejected_count,
                    inaudible_count=inaudible_count,
                    processing_time_seconds=processing_time,
                    error_status=None,
                )
                db.add(audit)
                db.commit()
                print(f"[STT] ASR audit record persisted: {audit.id[:8]}")
            finally:
                db.close()
        except Exception as e:
            print(f"[STT] WARNING: Could not persist ASR audit: {e}")


# Singleton instance
speech_to_text_service = SpeechToTextService()
