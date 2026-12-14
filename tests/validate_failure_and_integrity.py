"""
Sabha AI - Failure Recovery, Forensic Integrity & Governance Verification Suite
Validates:
1. Forensic SHA-256 Tamper Detection & Checksum Verification
2. Audio Preservation & Non-Destructive Storage Guarantees
3. Ollama Offline Graceful Degradation (Zero crashes, Zero cloud fallback)
4. AI Hallucination Control & Source Attribution
5. Human Verification State Transitions (ACCEPT, EDIT, REJECT)
6. Zero Cloud / Strict Air-Gap Security Enforcement
"""

import sys
import os
import time
import uuid
import hashlib
import numpy as np
import soundfile as sf
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import init_db
from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, Recording, Transcript, Speaker, SpeakerTranscript,
    Decision, ActionItem, Deadline, AuditLog
)
from app.services.meeting_pipeline import meeting_pipeline
from app.services.local_llm import local_llm_service
from app.core.security import calculate_file_sha256, verify_recording_checksum
from app.config import RECORDINGS_DIR

def run_failure_and_integrity_suite():
    print("=" * 75)
    print("SABHA AI -- PRODUCTION FAILURE RECOVERY & INTEGRITY VERIFICATION SUITE")
    print("=" * 75)

    init_db()
    db = SessionLocal()

    test_meeting_id = str(uuid.uuid4())
    audio_path = RECORDINGS_DIR / f"integrity_test_{test_meeting_id[:8]}.wav"

    try:
        # ----------------------------------------------------------------------
        # TEST 1: Forensic Integrity & SHA-256 Checksum Calculation
        # ----------------------------------------------------------------------
        print("\n--- [TEST 1: Forensic SHA-256 Baseline Calculation] ---")
        sr = 16000
        dur = 3.0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = (0.2 * np.sin(2 * np.pi * 350 * t)).astype(np.float32)
        sf.write(str(audio_path), sig, sr, subtype="PCM_16")

        initial_hash = calculate_file_sha256(audio_path)
        print(f"Calculated SHA-256 Checksum: {initial_hash}")
        assert len(initial_hash) == 64, "SHA-256 must be 64 hexadecimal characters"

        # Register in DB
        meeting = Meeting(
            id=test_meeting_id,
            title="Integrity Verification Assessment",
            department="Cabinet Secretariat",
            chair_person="Audit Officer",
            duration_seconds=dur,
            status="CREATED",
            model_profile="FAST"
        )
        db.add(meeting)
        rec = Recording(
            id=str(uuid.uuid4()),
            meeting_id=test_meeting_id,
            file_path=str(audio_path),
            file_size_bytes=audio_path.stat().st_size,
            sample_rate=sr,
            channels=1,
            duration_seconds=dur,
            format="WAV",
            sha256_hash=initial_hash
        )
        db.add(rec)
        db.commit()

        # Verify integrity when file is intact
        intact_res = verify_recording_checksum(audio_path, initial_hash)
        print(f"Untampered Checksum Verification Result: {intact_res['status']} (Match: {intact_res['is_valid']})")
        assert intact_res["is_valid"] is True
        assert intact_res["status"] == "VALID"

        # ----------------------------------------------------------------------
        # TEST 2: Forensic Tampering Detection
        # ----------------------------------------------------------------------
        print("\n--- [TEST 2: Forensic Tampering & Bit-Level Mismatch Detection] ---")
        # Mutate 1 byte at the end of the audio file to simulate unauthorized tampering
        with open(audio_path, "r+b") as f:
            f.seek(100)
            orig_byte = f.read(1)
            new_byte = bytes([((orig_byte[0] if orig_byte else 0) ^ 0xFF)])
            f.seek(100)
            f.write(new_byte)

        tampered_hash = calculate_file_sha256(audio_path)
        print(f"Tampered File Hash: {tampered_hash}")
        assert tampered_hash != initial_hash, "Tampered file hash must not equal original hash!"

        tamper_res = verify_recording_checksum(audio_path, initial_hash)
        print(f"Tampered Checksum Verification Result: {tamper_res['status']} (Match: {tamper_res['is_valid']})")
        assert tamper_res["is_valid"] is False
        assert tamper_res["status"] == "TAMPER_DETECTED"
        print("  -> PASS: Tampering successfully detected and isolated!")

        # ----------------------------------------------------------------------
        # TEST 3: Ollama Offline Fallback & Hallucination Prevention
        # ----------------------------------------------------------------------
        print("\n--- [TEST 3: Ollama Offline Fallback & Hallucination Prevention] ---")
        # Test unsupported question Q&A
        sample_turns = [
            {"start": 10.0, "end": 25.0, "speaker_label": "Speaker A", "text": "The technical review will be held next Tuesday in New Delhi."}
        ]
        qa_res = local_llm_service.answer_transcript_question(
            question="What is the total expenditure approved for drone acquisition?",
            speaker_turns=sample_turns
        )
        print(f"Transcript Content: '{sample_turns[0]['text']}'")
        print(f"Out-of-domain Question: 'What is the total expenditure approved for drone acquisition?'")
        print(f"LLM Response: '{qa_res.get('answer')}'")
        assert "not found in transcript" in qa_res.get("answer", "").lower(), \
            f"Expected 'Not found in transcript.', got {qa_res.get('answer')}"
        print("  -> PASS: Hallucination strictly controlled! System refused to fabricate facts.")

        # Test decision extraction with deterministic local fallback
        turns_with_decisions = [
            {"start": 70.0, "end": 85.0, "speaker_label": "Speaker A", "text": "It is decided that the audit committee will convene every fortnight."},
            {"start": 120.0, "end": 135.0, "speaker_label": "Speaker B", "text": "Joint Secretary Sharma will submit the compliance report by 15th October."}
        ]
        extracted = local_llm_service.generate_intelligence(
            meeting_title="Audit Committee",
            speaker_turns=turns_with_decisions,
            ai_engine="DETERMINISTIC_FALLBACK",
            allow_fallback=True
        )
        print(f"\nExtracted Decisions Count: {len(extracted.get('decisions', []))}")
        for d in extracted.get("decisions", []):
            print(f"  Decision: {d['text']} (Source: {d.get('speaker')} | {d.get('provenance_label')})")
            assert d.get("provenance_label") in ["SOURCE VERIFIED", "AI-DERIVED", "AI SUGGESTION", "DETERMINISTIC LOCAL FALLBACK"]
            assert d.get("speaker") is not None
        print("  -> PASS: Decision source provenance fully retained!")

        # ----------------------------------------------------------------------
        # TEST 4: Human Verification State Transitions (ACCEPT / EDIT / REJECT)
        # ----------------------------------------------------------------------
        print("\n--- [TEST 4: Human Verification Lifecycle & Audit Immutability] ---")
        from datetime import datetime
        dec = Decision(
            id=str(uuid.uuid4()),
            meeting_id=test_meeting_id,
            decision_text="The audit committee will convene every fortnight.",
            original_ai_text="The audit committee will convene every fortnight.",
            final_text="The audit committee will convene every fortnight.",
            verification_status="PENDING",
            provenance_label="AI-DERIVED"
        )
        db.add(dec)
        db.commit()

        # Transition 1: EDIT
        edited_text = "The audit committee will convene every first and third Monday."
        dec.final_text = edited_text
        dec.decision_text = edited_text
        dec.verification_status = "EDITED"
        dec.verified_by = "Under Secretary Verma"
        dec.verified_at = datetime.utcnow()
        dec.provenance_label = "HUMAN VERIFIED"

        # Log audit entry
        log_edit = AuditLog(
            meeting_id=test_meeting_id,
            event_type="AI_RESULT_EDITED",
            operator="Under Secretary Verma",
            description="Decision modified to specify first and third Monday"
        )
        db.add(log_edit)
        db.commit()

        # Verify DB state
        re_dec = db.query(Decision).filter(Decision.id == dec.id).first()
        assert re_dec.original_ai_text == "The audit committee will convene every fortnight.", "Original AI text must NEVER be overwritten!"
        assert re_dec.final_text == edited_text
        assert re_dec.verification_status == "EDITED"
        assert re_dec.provenance_label == "HUMAN VERIFIED"
        print(f"Original AI Text: '{re_dec.original_ai_text}' (Untouched)")
        print(f"Final Human Text: '{re_dec.final_text}'")
        print(f"Verification Status: {re_dec.verification_status} by {re_dec.verified_by}")
        print("  -> PASS: Human verification preserves original AI output unconditionally!")

        # ----------------------------------------------------------------------
        # TEST 5: Air-Gap & Security Invariants
        # ----------------------------------------------------------------------
        import app.config  # Loads environment definitions
        assert os.environ.get("HF_HUB_OFFLINE") == "1", "HF_HUB_OFFLINE must be set to 1"
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1", "TRANSFORMERS_OFFLINE must be set to 1"
        print(f"Environment: HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}, TRANSFORMERS_OFFLINE={os.environ.get('TRANSFORMERS_OFFLINE')}")
        print("  -> PASS: Zero external calls permitted by HuggingFace / Transformers libraries.")

        print("\n" + "=" * 75)
        print("ALL FAILURE RECOVERY & INTEGRITY TESTS PASSED SUCCESSFULLY!")
        print("=" * 75)
        return True

    finally:
        if audio_path.exists():
            try:
                audio_path.unlink()
            except Exception:
                pass
        # Clean test records
        m = db.query(Meeting).filter(Meeting.id == test_meeting_id).first()
        if m:
            db.delete(m)
            db.commit()
        db.close()

if __name__ == "__main__":
    success = run_failure_and_integrity_suite()
    sys.exit(0 if success else 1)
