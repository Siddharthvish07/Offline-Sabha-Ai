"""
Sabha AI - Audio API Endpoints
Hardware device discovery, streaming audio playback, and live VU meter telemetry.
"""

from pathlib import Path
from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from app.services.audio_recorder import audio_recorder
from app.config import RECORDINGS_DIR

router = APIRouter(prefix="/api/audio", tags=["Audio Subsystem"])

@router.get("/devices")
def get_audio_devices():
    """List all detected physical room microphones"""
    devices = audio_recorder.list_input_devices()
    return {"devices": devices}

@router.get("/level")
def get_recording_level():
    """Real-time VU meter telemetry and recording timer for Active Meeting UI"""
    return audio_recorder.get_recording_status()

@router.get("/{meeting_id}/file")
def get_audio_file(meeting_id: str):
    """Serve lossless WAV audio with range-request capability for timestamp seeking"""
    wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"
    if not wav_path.exists():
        raise HTTPException(status_code=404, detail="Audio recording file not found.")

    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        filename=f"recording_{meeting_id[:8]}.wav"
    )

@router.get("/{meeting_id}/verify_integrity")
def verify_recording_integrity(meeting_id: str):
    """Forensic verification: recalculate SHA-256 digest and compare against recorded evidence hash"""
    from app.database.connection import SessionLocal
    from app.database.schema import Recording
    from app.core.security import SecurityManager
    from app.core.audit import AuditService

    db = SessionLocal()
    try:
        rec = db.query(Recording).filter(Recording.meeting_id == meeting_id).first()
        if not rec:
            raise HTTPException(status_code=404, detail="Recording evidence record not found.")

        wav_path = Path(rec.file_path)
        if not wav_path.exists():
            wav_path = RECORDINGS_DIR / f"{meeting_id}.wav"

        if not wav_path.exists():
            raise HTTPException(status_code=404, detail="Physical audio file missing from storage.")

        actual_sha256 = SecurityManager.calculate_file_sha256(wav_path)
        expected_sha256 = rec.sha256_hash
        is_valid = (actual_sha256 == expected_sha256)

        evt_type = "FORENSIC_INTEGRITY_VERIFIED" if is_valid else "FORENSIC_TAMPER_DETECTED"
        desc = (
            f"Forensic check PASSED for meeting {meeting_id[:8]} (Hash: {actual_sha256[:16]}...)"
            if is_valid else
            f"CRITICAL: Audio forensic mismatch for meeting {meeting_id[:8]}! Expected {expected_sha256}, got {actual_sha256}"
        )

        AuditService.log_event(
            db,
            event_type=evt_type,
            description=desc,
            meeting_id=meeting_id,
            metadata={"expected_sha256": expected_sha256, "actual_sha256": actual_sha256, "is_valid": is_valid}
        )

        return {
            "meeting_id": meeting_id,
            "is_valid": is_valid,
            "status": "INTEGRITY_VERIFIED" if is_valid else "TAMPER_DETECTED",
            "expected_sha256": expected_sha256,
            "actual_sha256": actual_sha256,
            "file_size_bytes": wav_path.stat().st_size,
            "file_path": str(wav_path)
        }
    finally:
        db.close()
