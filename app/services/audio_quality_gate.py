"""
Sabha AI - Audio Quality Gate (Point 9 — Permanent Architecture)
Inspects audio before ASR. Prevents silence, noise, and clipping
from being sent to Faster-Whisper and producing hallucinated text.

Architecture contract:
    THE SYSTEM MUST PREFER UNCERTAINTY OVER HALLUCINATION.

If audio quality is too poor to reliably transcribe, the segment
must be marked [AUDIO QUALITY TOO LOW] with its timestamp.
"""

import json
import uuid
import numpy as np
import soundfile as sf
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional

MIN_RMS_LEVEL = 0.003
MAX_SILENCE_RATIO = 0.92
CLIPPING_THRESHOLD = 0.99
MIN_DURATION_SECONDS = 0.5
MIN_SNR_DB = 5.0
FRAME_SIZE_MS = 20


class AudioQualityGate:
    """Pre-ASR audio quality inspector."""

    def inspect(
        self,
        audio_path: Path,
        meeting_id: str,
        processing_run_id: Optional[str] = None
    ) -> Dict[str, Any]:
        flags: List[str] = []

        if not audio_path.exists():
            return {
                "id": str(uuid.uuid4()),
                "meeting_id": meeting_id,
                "processing_run_id": processing_run_id,
                "quality_pass": False,
                "quality_flags": ["AUDIO_FILE_MISSING"],
                "rms_level": 0.0, "peak_level": 0.0,
                "clipping_detected": False, "silence_ratio": 1.0,
                "snr_estimate_db": 0.0, "duration_seconds": 0.0,
                "sample_rate": 0, "channels": 0, "bit_depth": "unknown",
                "created_at": datetime.utcnow(),
            }

        try:
            audio_info = sf.info(str(audio_path))
            audio_data, sample_rate = sf.read(str(audio_path), dtype="float32")
        except Exception as e:
            return {
                "id": str(uuid.uuid4()),
                "meeting_id": meeting_id,
                "processing_run_id": processing_run_id,
                "quality_pass": False,
                "quality_flags": [f"AUDIO_READ_ERROR: {str(e)[:80]}"],
                "rms_level": 0.0, "peak_level": 0.0,
                "clipping_detected": False, "silence_ratio": 1.0,
                "snr_estimate_db": 0.0, "duration_seconds": 0.0,
                "sample_rate": 0, "channels": 0, "bit_depth": "unknown",
                "created_at": datetime.utcnow(),
            }

        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1)

        duration = len(audio_data) / float(sample_rate)
        channels = audio_info.channels
        bit_depth = str(audio_info.subtype)

        if duration < MIN_DURATION_SECONDS:
            flags.append(f"DURATION_TOO_SHORT: {duration:.2f}s")

        rms = float(np.sqrt(np.mean(np.square(audio_data))))
        if rms < MIN_RMS_LEVEL:
            flags.append(f"RMS_TOO_LOW: {rms:.5f}")

        peak = float(np.max(np.abs(audio_data)))
        clipping = peak >= CLIPPING_THRESHOLD
        if clipping:
            flags.append(f"CLIPPING_DETECTED: peak={peak:.4f}")

        frame_len = int(sample_rate * FRAME_SIZE_MS / 1000)
        n_frames = len(audio_data) // frame_len
        if n_frames > 0:
            frames = audio_data[:n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
            silence_frames = int(np.sum(frame_rms < MIN_RMS_LEVEL))
            silence_ratio = silence_frames / n_frames
        else:
            silence_ratio = 1.0
            frame_rms = np.array([0.0])
        if silence_ratio > MAX_SILENCE_RATIO:
            flags.append(f"HIGH_SILENCE_RATIO: {silence_ratio:.2%}")

        snr_db = 0.0
        if n_frames > 1:
            frame_rms_sorted = np.sort(frame_rms)
            noise_floor = float(np.mean(frame_rms_sorted[:max(1, n_frames // 10)])) + 1e-10
            signal_rms = float(np.mean(frame_rms_sorted[n_frames // 2:])) + 1e-10
            snr_db = round(20.0 * float(np.log10(signal_rms / noise_floor)), 1)
            if snr_db < MIN_SNR_DB:
                flags.append(f"LOW_SNR: {snr_db:.1f}dB")

        if sample_rate != 16000:
            flags.append(f"NON_STANDARD_SAMPLE_RATE: {sample_rate}Hz")

        hard_fail = rms < MIN_RMS_LEVEL or duration < MIN_DURATION_SECONDS
        quality_pass = not hard_fail

        status = "PASS" if quality_pass else "FAIL"
        flag_str = "; ".join(flags) if flags else "none"
        print(f"[AudioQualityGate] {status} | RMS={rms:.4f} | Peak={peak:.4f} | "
              f"Silence={silence_ratio:.1%} | SNR~{snr_db:.1f}dB | "
              f"Duration={duration:.2f}s | Flags: {flag_str}")

        return {
            "id": str(uuid.uuid4()),
            "meeting_id": meeting_id,
            "processing_run_id": processing_run_id,
            "quality_pass": quality_pass,
            "quality_flags": flags,
            "rms_level": round(rms, 6),
            "peak_level": round(peak, 6),
            "clipping_detected": clipping,
            "silence_ratio": round(silence_ratio, 4),
            "snr_estimate_db": snr_db,
            "duration_seconds": round(duration, 3),
            "sample_rate": sample_rate,
            "channels": channels,
            "bit_depth": bit_depth,
            "created_at": datetime.utcnow(),
        }

    def persist_report(self, db, report: Dict[str, Any]) -> None:
        try:
            from app.database.schema import AudioQualityReport
            rec = AudioQualityReport(
                id=report["id"],
                meeting_id=report["meeting_id"],
                processing_run_id=report.get("processing_run_id"),
                sample_rate=report.get("sample_rate"),
                channels=report.get("channels"),
                bit_depth=report.get("bit_depth"),
                duration_seconds=report.get("duration_seconds"),
                rms_level=report.get("rms_level"),
                peak_level=report.get("peak_level"),
                clipping_detected=report.get("clipping_detected", False),
                silence_ratio=report.get("silence_ratio"),
                snr_estimate_db=report.get("snr_estimate_db"),
                quality_pass=report.get("quality_pass", True),
                quality_flags=json.dumps(report.get("quality_flags", [])),
                created_at=report.get("created_at", datetime.utcnow())
            )
            db.add(rec)
            db.commit()
        except Exception as e:
            print(f"[AudioQualityGate] WARNING: Could not persist report: {e}")


audio_quality_gate = AudioQualityGate()
