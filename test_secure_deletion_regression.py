"""
Regression Test Suite: Sabha AI Secure Meeting Deletion
Validates:
1. Exact state requested: 5 turns + 0 raw segments + no audio on disk + 3 insights + 1 decision + 1 action + 1 deadline
2. State with actual physical audio + export files on disk, ensuring only that meeting's files are deleted
   and unrelated files are strictly preserved.
3. Verification across: Preview endpoint -> Delete API -> DB removal -> Disk file cleanup -> Audit Trail -> 404 on subsequent fetch.
"""

import sys
import uuid
import json
import sqlite3
import requests
from pathlib import Path
from datetime import datetime

from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, Recording, Transcript, Speaker, SpeakerTranscript,
    AiInsight, Decision, ActionItem, Deadline, MeetingMinutes,
    ProcessingJob, ProcessingRun, Export, AuditLog
)
from app.config import RECORDINGS_DIR, EXPORTS_DIR

BASE_URL = "http://127.0.0.1:8765"

def test_case_1_exact_state():
    print("\n" + "=" * 70)
    print("TEST CASE 1: Exact State Deletion")
    print("5 turns + 0 raw segments + no audio on disk + 3 insights + 1 decision + 1 action + 1 deadline")
    print("=" * 70)

    m_id = f"test_del_exact_{uuid.uuid4().hex[:8]}"
    title = f"Test Meeting Exact State ({m_id})"
    non_existent_audio = RECORDINGS_DIR / f"{m_id}.wav"
    if non_existent_audio.exists():
        non_existent_audio.unlink()

    db = SessionLocal()
    try:
        meeting = Meeting(
            id=m_id,
            title=title,
            department="Administration",
            status="COMPLETED",
            scheduled_date=datetime.utcnow(),
            duration_seconds=180.0
        )
        db.add(meeting)

        recording = Recording(
            id=f"rec_{uuid.uuid4().hex[:8]}",
            meeting_id=m_id,
            file_path=str(non_existent_audio),
            file_size_bytes=0,
            duration_seconds=180.0,
            sample_rate=16000,
            channels=1,
            format="WAV"
        )
        db.add(recording)

        transcript = Transcript(
            id=f"tr_{uuid.uuid4().hex[:8]}",
            meeting_id=m_id,
            raw_text="Sample raw transcript",
            enhanced_text="Sample enhanced transcript"
        )
        db.add(transcript)

        spk1 = Speaker(id=f"spk_{uuid.uuid4().hex[:8]}", meeting_id=m_id, speaker_label="Speaker A", display_name="Participant 1")
        spk2 = Speaker(id=f"spk_{uuid.uuid4().hex[:8]}", meeting_id=m_id, speaker_label="Speaker B", display_name="Participant 2")
        db.add_all([spk1, spk2])
        db.flush()

        # Exactly 5 turns (0 raw segments)
        for i in range(5):
            turn = SpeakerTranscript(
                id=f"turn_{i}_{uuid.uuid4().hex[:6]}",
                meeting_id=m_id,
                speaker_id=spk1.id if i % 2 == 0 else spk2.id,
                start_time=i * 10.0,
                end_time=(i + 1) * 10.0,
                text=f"Enhanced statement turn {i}",
                raw_text=f"Raw statement turn {i}",
                enhanced_text=f"Enhanced statement turn {i}"
            )
            db.add(turn)

        # 3 Insights
        for i in range(3):
            ins = AiInsight(
                id=f"ins_{i}_{uuid.uuid4().hex[:6]}",
                meeting_id=m_id,
                insight_type="key_point",
                content=f"Strategic Insight #{i+1} documented for policy alignment."
            )
            db.add(ins)

        # 1 Decision
        dec = Decision(
            id=f"dec_{uuid.uuid4().hex[:6]}",
            meeting_id=m_id,
            decision_text="Approved institutional policy for immediate offline deployment."
        )
        db.add(dec)

        # 1 Action Item
        act = ActionItem(
            id=f"act_{uuid.uuid4().hex[:6]}",
            meeting_id=m_id,
            task_description="Deploy firmware upgrade to secure local servers.",
            assigned_name="IT Operations Lead"
        )
        db.add(act)

        # 1 Deadline
        dl = Deadline(
            id=f"dl_{uuid.uuid4().hex[:6]}",
            meeting_id=m_id,
            deadline_date_str="2026-10-15",
            description="Complete end-to-end verification and compliance report."
        )
        db.add(dl)

        # MoM, Job, Run
        mm = MeetingMinutes(
            id=f"mm_{uuid.uuid4().hex[:6]}",
            meeting_id=m_id,
            title="Official Minutes of Meeting",
            formal_mom_markdown="# Minutes of Meeting\n\nOfficial Draft",
            status="DRAFT"
        )
        db.add(mm)

        pj = ProcessingJob(
            id=f"pj_{uuid.uuid4().hex[:6]}",
            meeting_id=m_id,
            status="COMPLETED",
            progress_percent=100
        )
        db.add(pj)

        pr = ProcessingRun(
            id=f"pr_{uuid.uuid4().hex[:6]}",
            meeting_id=m_id,
            run_number=1,
            trigger="PIPELINE",
            whisper_model="small",
            whisper_profile="BALANCED",
            status="SUCCESS"
        )
        db.add(pr)

        db.commit()
    finally:
        db.close()

    print(f"Created meeting '{m_id}' with all 5 turns, 0 raw segments, 3 insights, 1 dec, 1 act, 1 dl.")

    # 2. Test Deletion Preview API
    preview_url = f"{BASE_URL}/api/meetings/{m_id}/deletion_preview"
    resp = requests.get(preview_url)
    assert resp.status_code == 200, f"Preview failed: {resp.status_code} {resp.text}"
    preview_data = resp.json()

    print("[Preview API Response Verified]:")
    print(f"  Meeting ID: {preview_data.get('meeting_id')}")
    print(f"  Transcripts (turns): {preview_data.get('transcripts_count')} (expected 5)")
    print(f"  Raw segments: {preview_data.get('raw_segments_count')} (expected 0)")
    print(f"  Insights: {preview_data.get('ai_insights_count')} (expected 3)")
    print(f"  Decisions: {preview_data.get('decisions_count')} (expected 1)")
    print(f"  Actions: {preview_data.get('actions_count')} (expected 1)")
    print(f"  Deadlines: {preview_data.get('deadlines_count')} (expected 1)")
    print(f"  Audio Exists: {preview_data.get('audio_file', {}).get('exists')} (expected False)")

    assert preview_data.get('transcripts_count') == 5
    assert preview_data.get('raw_segments_count') == 0
    assert preview_data.get('ai_insights_count') == 3
    assert preview_data.get('decisions_count') == 1
    assert preview_data.get('actions_count') == 1
    assert preview_data.get('deadlines_count') == 1
    assert preview_data.get('audio_file', {}).get('exists') is False

    # 3. Test Secure Delete API
    delete_url = f"{BASE_URL}/api/meetings/{m_id}/secure_delete"
    payload = {
        "delete_audio": True,
        "delete_exports": True,
        "delete_associated_files": True,
        "delete_database_records": True,
        "delete_from_db": True,
        "confirmation": True,
        "operator": "REGRESSION_TESTER"
    }

    del_resp = requests.post(delete_url, json=payload)
    print(f"\n[Delete API Response]: HTTP {del_resp.status_code}")
    print(f"  Body: {del_resp.text}")
    assert del_resp.status_code == 200, f"Delete failed: {del_resp.status_code} {del_resp.text}"

    del_data = del_resp.json()
    assert del_data.get("status") == "SECURELY_DELETED"
    assert del_data.get("meeting_id") == m_id
    assert del_data.get("database_records_deleted") is True
    assert len(del_data.get("missing_files", [])) >= 1, "Missing audio must be recorded in missing_files"

    # 4. Verify Database Records Are Completely Purged
    db = SessionLocal()
    try:
        m = db.query(Meeting).filter(Meeting.id == m_id).first()
        assert m is None, "Meeting row must be completely removed from DB!"

        assert db.query(Recording).filter(Recording.meeting_id == m_id).count() == 0
        assert db.query(Transcript).filter(Transcript.meeting_id == m_id).count() == 0
        assert db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == m_id).count() == 0
        assert db.query(Speaker).filter(Speaker.meeting_id == m_id).count() == 0
        assert db.query(AiInsight).filter(AiInsight.meeting_id == m_id).count() == 0
        assert db.query(Decision).filter(Decision.meeting_id == m_id).count() == 0
        assert db.query(ActionItem).filter(ActionItem.meeting_id == m_id).count() == 0
        assert db.query(Deadline).filter(Deadline.meeting_id == m_id).count() == 0
        assert db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == m_id).count() == 0
        assert db.query(ProcessingJob).filter(ProcessingJob.meeting_id == m_id).count() == 0
        assert db.query(ProcessingRun).filter(ProcessingRun.meeting_id == m_id).count() == 0

        # 5. Verify Permanent Institutional Audit Log
        audit_row = db.query(AuditLog).filter(
            AuditLog.meeting_id == m_id,
            AuditLog.event_type == "MEETING_DELETED"
        ).first()
        assert audit_row is not None, "Institutional audit log for MEETING_DELETED must exist!"
        print(f"\n[Audit Log Verified]:")
        print(f"  Event: {audit_row.event_type}")
        print(f"  Description: {audit_row.description}")
        print(f"  Operator: {audit_row.operator}")
        meta = json.loads(audit_row.metadata_json)
        print(f"  Missing files recorded: {meta.get('missing_files')}")
        assert meta.get("success") is True
    finally:
        db.close()

    # 6. Verify Meeting Is No Longer Accessible via API
    get_resp = requests.get(f"{BASE_URL}/api/meetings/{m_id}")
    assert get_resp.status_code == 404, f"Meeting should return 404, got {get_resp.status_code}"

    # Verify Meeting Is Not in Meeting List
    list_resp = requests.get(f"{BASE_URL}/api/meetings")
    if list_resp.status_code == 200:
        data = list_resp.json()
        meetings = data.get("meetings", []) if isinstance(data, dict) else data
        all_ids = [m["id"] for m in meetings]
        assert m_id not in all_ids, f"Deleted meeting '{m_id}' must not appear in meeting list!"

    print(">>> PASS: Test Case 1 passed all verification criteria!\n")


def test_case_2_with_physical_files():
    print("\n" + "=" * 70)
    print("TEST CASE 2: Deletion with Real Audio and Export Files on Disk")
    print("Ensures target meeting's files are removed and unrelated files are preserved.")
    print("=" * 70)

    m_id = f"test_del_files_{uuid.uuid4().hex[:8]}"
    title = f"Test Meeting With Files ({m_id})"

    # Target meeting files
    audio_path = RECORDINGS_DIR / f"{m_id}.wav"
    export_path = EXPORTS_DIR / f"{m_id}_summary.pdf"
    audio_path.write_bytes(b"RIFF....WAVEfmt ....data....test audio content")
    export_path.write_bytes(b"%PDF-1.4 test export document content")

    # Unrelated files that MUST NOT be touched
    unrelated_audio = RECORDINGS_DIR / "unrelated_meeting_to_keep.wav"
    unrelated_export = EXPORTS_DIR / "unrelated_document_to_keep.pdf"
    unrelated_audio.write_bytes(b"RIFF....WAVEfmt ....KEEP ME SAFE")
    unrelated_export.write_bytes(b"%PDF-1.4 KEEP ME SAFE")

    db = SessionLocal()
    try:
        meeting = Meeting(
            id=m_id,
            title=title,
            department="Legal",
            status="COMPLETED",
            scheduled_date=datetime.utcnow(),
            duration_seconds=60.0
        )
        db.add(meeting)

        rec = Recording(
            id=f"rec_{uuid.uuid4().hex[:8]}",
            meeting_id=m_id,
            file_path=str(audio_path),
            file_size_bytes=len(audio_path.read_bytes()),
            duration_seconds=60.0,
            sample_rate=16000,
            channels=1,
            format="WAV"
        )
        db.add(rec)

        exp = Export(
            id=f"exp_{uuid.uuid4().hex[:8]}",
            meeting_id=m_id,
            export_type="PDF_SUMMARY",
            file_path=str(export_path),
            file_size_bytes=len(export_path.read_bytes())
        )
        db.add(exp)
        db.commit()
    finally:
        db.close()

    print(f"Created meeting '{m_id}' with physical audio ({audio_path}) and export ({export_path}).")
    print(f"Created unrelated files: {unrelated_audio.name}, {unrelated_export.name}")

    # Check Preview
    resp = requests.get(f"{BASE_URL}/api/meetings/{m_id}/deletion_preview")
    assert resp.status_code == 200
    prev = resp.json()
    assert prev.get("audio_file", {}).get("exists") is True
    assert prev.get("exports_count") == 1

    # Execute Secure Delete
    del_resp = requests.post(f"{BASE_URL}/api/meetings/{m_id}/secure_delete", json={
        "delete_audio": True,
        "delete_exports": True,
        "delete_database_records": True,
        "confirmation": True,
        "operator": "REGRESSION_TESTER_FILES"
    })
    assert del_resp.status_code == 200, f"Delete failed: {del_resp.text}"
    del_data = del_resp.json()
    print("[Delete API Result]:", del_data.get("status"), f"Deleted files count: {del_data.get('files_deleted_count')}")

    # Verify Disk Files
    assert not audio_path.exists(), f"Audio file '{audio_path}' should have been securely deleted from disk!"
    assert not export_path.exists(), f"Export file '{export_path}' should have been securely deleted from disk!"
    print("[PASS] Target audio file was deleted from disk.")
    print("[PASS] Target export file was deleted from disk.")

    # CRITICAL: Verify Unrelated Files Were NOT Deleted!
    assert unrelated_audio.exists(), "CRITICAL FAILURE: Unrelated audio file was deleted!"
    assert unrelated_export.exists(), "CRITICAL FAILURE: Unrelated export file was deleted!"
    print("[PASS] Unrelated audio file was strictly PRESERVED on disk.")
    print("[PASS] Unrelated export file was strictly PRESERVED on disk.")

    # Clean up test artifacts
    if unrelated_audio.exists():
        unrelated_audio.unlink()
    if unrelated_export.exists():
        unrelated_export.unlink()

    # Verify DB Purge
    db = SessionLocal()
    try:
        cnt = db.query(Meeting).filter(Meeting.id == m_id).count()
        assert cnt == 0
    finally:
        db.close()

    print(">>> PASS: Test Case 2 passed all verification criteria!\n")

if __name__ == "__main__":
    try:
        test_case_1_exact_state()
        test_case_2_with_physical_files()
        print("=" * 70)
        print("ALL SECURE MEETING DELETION REGRESSION TESTS COMPLETED SUCCESSFULLY!")
        print("=" * 70)
        sys.exit(0)
    except AssertionError as ae:
        print(f"\n[TEST ASSERTION FAILED]: {ae}")
        sys.exit(1)
    except Exception as ex:
        print(f"\n[UNEXPECTED TEST ERROR]: {ex}")
        import traceback
        traceback.print_exc()
        sys.exit(2)
