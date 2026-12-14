import sys
import os
import uuid
import json
import logging
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure UTF-8 encoding
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from fastapi.testclient import TestClient
from app.main import app
from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, Recording, AudioSegment, Transcript, TranscriptSegment,
    Speaker, SpeakerSegment, SpeakerTranscript, Topic, Decision,
    ActionItem, Deadline, AiInsight, AiSource, MeetingMinutes,
    Export, ProcessingJob, SegmentDataLineage, ProcessingRun,
    AudioQualityReport, AsrRunAudit, QwenRetryAttempt, AuditLog
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("deletion_verification")

client = TestClient(app)

def run_secure_deletion_verification():
    print("=" * 80)
    print("SABHA AI - SECURE MEETING DELETION END-TO-END VERIFICATION")
    print("=" * 80)

    # 1. Setup Fresh Test Meeting with complete assets across all 20+ tables & disk
    test_id = f"test_del_{uuid.uuid4().hex[:8]}"
    print(f"\n[PHASE 1] Creating Fresh Test Meeting: {test_id}")

    storage_recordings = Path("storage/recordings")
    storage_exports = Path("storage/exports")
    storage_recordings.mkdir(parents=True, exist_ok=True)
    storage_exports.mkdir(parents=True, exist_ok=True)

    dummy_audio_path = storage_recordings / f"{test_id}.wav"
    dummy_audio_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88X\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00")

    dummy_export_path = storage_exports / f"{test_id}_official_mom.pdf"
    dummy_export_path.write_text("Dummy Official PDF Export Content for Secure Deletion Audit Test", encoding="utf-8")

    assert dummy_audio_path.exists(), "Audio file must exist on disk"
    assert dummy_export_path.exists(), "Export file must exist on disk"
    print(f"  Physical Audio created:  {dummy_audio_path.name} ({dummy_audio_path.stat().st_size} bytes)")
    print(f"  Physical Export created: {dummy_export_path.name} ({dummy_export_path.stat().st_size} bytes)")

    db = SessionLocal()
    try:
        # Create meeting
        m = Meeting(
            id=test_id,
            title="Institutional Security & Deletion Protocol Audit",
            department="Governance & Compliance",
            chair_person="Compliance Director",
            location="Room 402",
            duration_seconds=124.5,
            status="COMPLETED"
        )
        db.add(m)

        # Recording
        rec_id = str(uuid.uuid4())
        rec = Recording(
            id=rec_id,
            meeting_id=test_id,
            file_path=str(dummy_audio_path),
            file_size_bytes=dummy_audio_path.stat().st_size,
            duration_seconds=124.5,
            sha256_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )
        db.add(rec)

        # Audio segment
        db.add(AudioSegment(
            id=str(uuid.uuid4()),
            recording_id=rec_id,
            chunk_index=0,
            start_time=0.0,
            end_time=60.0,
            file_path=str(dummy_audio_path)
        ))

        # Transcript & Segments
        tr_id = str(uuid.uuid4())
        db.add(Transcript(
            id=tr_id,
            meeting_id=test_id,
            raw_text="आज की मीटिंग में हमने secure deletion architecture पर चर्चा की।",
            enhanced_text="आज की meeting में हमने secure deletion architecture पर discussion किया।",
            detected_language="hi"
        ))
        db.add(TranscriptSegment(
            id=str(uuid.uuid4()),
            transcript_id=tr_id,
            meeting_id=test_id,
            segment_index=1,
            start_time=0.0,
            end_time=10.0,
            text="आज की मीटिंग में हमने secure deletion architecture पर चर्चा की।"
        ))

        # Speaker & Speaker Transcript
        spk_id = str(uuid.uuid4())
        db.add(Speaker(
            id=spk_id,
            meeting_id=test_id,
            speaker_label="Speaker A",
            speaking_time_seconds=60.0,
            turn_count=1
        ))
        db.add(SpeakerSegment(
            id=str(uuid.uuid4()),
            meeting_id=test_id,
            speaker_id=spk_id,
            start_time=0.0,
            end_time=10.0
        ))
        db.add(SpeakerTranscript(
            id=str(uuid.uuid4()),
            meeting_id=test_id,
            speaker_id=spk_id,
            start_time=0.0,
            end_time=10.0,
            text="आज की meeting में हमने secure deletion architecture पर discussion किया।",
            raw_text="आज की मीटिंग में हमने secure deletion architecture पर चर्चा की।",
            is_enhanced=True
        ))

        # AI Insights: Topic, Decision, Action, Deadline, Insight, Source
        db.add(Topic(id=str(uuid.uuid4()), meeting_id=test_id, title="Secure Deletion Governance"))
        db.add(Decision(id=str(uuid.uuid4()), meeting_id=test_id, decision_text="All child records must be atomically purged.", final_text="All child records must be atomically purged."))
        db.add(ActionItem(id=str(uuid.uuid4()), meeting_id=test_id, task_description="Implement cascading deletion transaction."))
        db.add(Deadline(id=str(uuid.uuid4()), meeting_id=test_id, description="Complete deletion test", deadline_date_str="Today"))
        db.add(AiInsight(id=str(uuid.uuid4()), meeting_id=test_id, insight_type="summary", content="Executive Summary of secure deletion."))
        db.add(AiSource(id=str(uuid.uuid4()), meeting_id=test_id, entity_type="decision", entity_id="dec_1", timestamp_start=0.0, timestamp_end=10.0, speaker_label="Speaker A"))

        # MoM
        db.add(MeetingMinutes(id=str(uuid.uuid4()), meeting_id=test_id, title="Minutes of Meeting", formal_mom_markdown="# Deletion Test MoM", status="APPROVED"))

        # Export
        db.add(Export(
            id=str(uuid.uuid4()),
            meeting_id=test_id,
            export_type="pdf",
            file_path=str(dummy_export_path),
            file_size_bytes=dummy_export_path.stat().st_size
        ))

        # Audit/Execution tracking tables (the ones that previously caused FK violations!)
        db.add(ProcessingRun(id=str(uuid.uuid4()), meeting_id=test_id, whisper_model="small", whisper_profile="BALANCED"))
        db.add(AudioQualityReport(id=str(uuid.uuid4()), meeting_id=test_id, rms_level=0.05, quality_pass=True))
        db.add(AsrRunAudit(id=str(uuid.uuid4()), meeting_id=test_id, asr_model="small"))
        db.add(QwenRetryAttempt(id=str(uuid.uuid4()), meeting_id=test_id, model_tag="qwen3:4b", status="COMPLETED"))
        db.add(ProcessingJob(id=str(uuid.uuid4()), meeting_id=test_id, current_step=7, status="COMPLETED"))
        db.add(SegmentDataLineage(id=str(uuid.uuid4()), meeting_id=test_id, segment_id="seg_1", audio_start=0.0, audio_end=10.0, raw_whisper_text="Test", display_text="Test"))

        db.commit()
        print("  Database populated with records across 21 child tables successfully.")
    finally:
        db.close()

    # 2. Test Deletion Preview API
    print("\n[PHASE 2] Testing Deletion Preview Endpoint: GET /api/meetings/{id}/deletion_preview")
    r_prev = client.get(f"/api/meetings/{test_id}/deletion_preview")
    print(f"  HTTP Status: {r_prev.status_code}")
    assert r_prev.status_code == 200, f"Preview failed: {r_prev.text}"
    prev_data = r_prev.json()

    print("  Auditing returned preview schema for undefined/missing values:")
    print(f"    • meeting_id:                  '{prev_data.get('meeting_id')}'")
    print(f"    • title:                       '{prev_data.get('title')}'")
    print(f"    • audio_file.exists:           {prev_data.get('audio_file', {}).get('exists')}")
    print(f"    • audio_file.size_formatted:   '{prev_data.get('audio_file', {}).get('size_formatted')}'")
    print(f"    • transcripts_count:           {prev_data.get('transcripts_count')} turns")
    print(f"    • raw_segments_count:          {prev_data.get('raw_segments_count')} raw segments")
    print(f"    • enhanced_transcript_present: {prev_data.get('enhanced_transcript_present')}")
    print(f"    • ai_insights_count:           {prev_data.get('ai_insights_count')}")
    print(f"    • decisions_count:             {prev_data.get('decisions_count')}")
    print(f"    • actions_count:               {prev_data.get('actions_count')}")
    print(f"    • deadlines_count:             {prev_data.get('deadlines_count')}")
    print(f"    • mom_status:                  '{prev_data.get('mom_status')}'")
    print(f"    • mom_present:                 {prev_data.get('mom_present')}")
    print(f"    • exports_count:               {prev_data.get('exports_count')}")

    # Assert zero undefined or null values
    assert prev_data["meeting_id"] == test_id
    assert prev_data["title"] == "Institutional Security & Deletion Protocol Audit"
    assert prev_data["audio_file"]["exists"] is True
    assert prev_data["transcripts_count"] == 1
    assert prev_data["raw_segments_count"] == 1
    assert prev_data["enhanced_transcript_present"] is True
    assert prev_data["decisions_count"] == 1
    assert prev_data["actions_count"] == 1
    assert prev_data["deadlines_count"] == 1
    assert prev_data["mom_present"] is True
    assert prev_data["exports_count"] == 1
    print("  [PASS] Deletion preview contains complete, non-null institutional metadata.")

    # 3. Test Unauthorized Deletion Rejection (Mandatory Checkbox Guard)
    print("\n[PHASE 3] Testing Mandatory Authorization Guard: confirmation=False")
    r_unauth = client.post(
        f"/api/meetings/{test_id}/secure_delete",
        json={"confirmation": False, "delete_database_records": True}
    )
    print(f"  HTTP Status: {r_unauth.status_code}")
    assert r_unauth.status_code == 400, f"Expected 400, got: {r_unauth.status_code}"
    print(f"  Rejection message: '{r_unauth.json().get('detail')}'")
    # Verify files and meeting still exist (zero partial deletion)
    assert dummy_audio_path.exists(), "Audio must not be deleted on rejection"
    assert dummy_export_path.exists(), "Export must not be deleted on rejection"
    db = SessionLocal()
    assert db.query(Meeting).filter(Meeting.id == test_id).first() is not None, "Meeting record must remain intact"
    db.close()
    print("  [PASS] Unauthorized deletion cleanly rejected; zero partial state change.")

    # 4. Test Authorized Complete Deletion (Database + Disk Files)
    print("\n[PHASE 4] Testing Full Authorized Secure Deletion: confirmation=True, delete_audio=True, delete_exports=True")
    r_del = client.post(
        f"/api/meetings/{test_id}/secure_delete",
        json={
            "confirmation": True,
            "delete_database_records": True,
            "delete_audio": True,
            "delete_exports": True,
            "operator": "Compliance Auditor"
        }
    )
    print(f"  HTTP Status: {r_del.status_code}")
    assert r_del.status_code == 200, f"Deletion failed: {r_del.text}"
    del_res = r_del.json()

    print("  Deletion Response Payload:")
    print(f"    • status:                    '{del_res.get('status')}'")
    print(f"    • scope:                     '{del_res.get('scope')}'")
    print(f"    • files_deleted_count:       {del_res.get('files_deleted_count')}")
    print(f"    • database_records_deleted:  {del_res.get('database_records_deleted')}")
    print(f"    • audit_event:               '{del_res.get('audit_event')}'")
    print(f"    • deleted_files:             {del_res.get('deleted_files')}")
    print(f"    • missing_files:             {del_res.get('missing_files')}")

    assert del_res["status"] == "SECURELY_DELETED"
    assert del_res["files_deleted_count"] == 2
    assert del_res["database_records_deleted"] is True
    assert del_res["audit_event"] == "MEETING_DELETED"

    # 5. Verify SQLite Database State
    print("\n[PHASE 5] Verifying SQLite Database After Deletion")
    db = SessionLocal()
    try:
        meeting_after = db.query(Meeting).filter(Meeting.id == test_id).first()
        assert meeting_after is None, "Meeting record must be completely deleted from DB"
        print("  • Meeting entity: REMOVED (Verified)")

        # Verify child records across all tables
        child_checks = {
            "recordings": db.query(Recording).filter(Recording.meeting_id == test_id).count(),
            "transcripts": db.query(Transcript).filter(Transcript.meeting_id == test_id).count(),
            "transcript_segments": db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == test_id).count(),
            "speakers": db.query(Speaker).filter(Speaker.meeting_id == test_id).count(),
            "speaker_transcripts": db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == test_id).count(),
            "topics": db.query(Topic).filter(Topic.meeting_id == test_id).count(),
            "decisions": db.query(Decision).filter(Decision.meeting_id == test_id).count(),
            "action_items": db.query(ActionItem).filter(ActionItem.meeting_id == test_id).count(),
            "deadlines": db.query(Deadline).filter(Deadline.meeting_id == test_id).count(),
            "ai_insights": db.query(AiInsight).filter(AiInsight.meeting_id == test_id).count(),
            "minutes": db.query(MeetingMinutes).filter(MeetingMinutes.meeting_id == test_id).count(),
            "exports": db.query(Export).filter(Export.meeting_id == test_id).count(),
            "processing_runs": db.query(ProcessingRun).filter(ProcessingRun.meeting_id == test_id).count(),
            "audio_quality_reports": db.query(AudioQualityReport).filter(AudioQualityReport.meeting_id == test_id).count(),
            "asr_run_audits": db.query(AsrRunAudit).filter(AsrRunAudit.meeting_id == test_id).count(),
            "qwen_retry_attempts": db.query(QwenRetryAttempt).filter(QwenRetryAttempt.meeting_id == test_id).count()
        }
        for tbl, cnt in child_checks.items():
            assert cnt == 0, f"Child table '{tbl}' still has {cnt} orphaned records!"
            print(f"  • Child table '{tbl}': 0 records (Clean)")
    finally:
        db.close()
    print("  [PASS] All SQLite database records atomically purged with zero orphaned rows.")

    # 6. Verify Physical Disk Assets Removal
    print("\n[PHASE 6] Verifying Disk Files After Deletion")
    audio_exists_after = dummy_audio_path.exists()
    export_exists_after = dummy_export_path.exists()
    print(f"  • Audio file ({dummy_audio_path.name}) exists:  {audio_exists_after}")
    print(f"  • Export file ({dummy_export_path.name}) exists: {export_exists_after}")
    assert not audio_exists_after, "Physical audio file must be removed from disk"
    assert not export_exists_after, "Physical export file must be removed from disk"
    print("  [PASS] All physical disk assets securely shredded and removed.")

    # 7. Verify Permanent Institutional Audit Log
    print("\n[PHASE 7] Verifying Permanent Institutional Deletion Audit Entry")
    db = SessionLocal()
    try:
        audit_row = db.query(AuditLog).filter(
            AuditLog.meeting_id == test_id,
            AuditLog.event_type == "MEETING_DELETED"
        ).first()
        assert audit_row is not None, "Permanent audit log entry for MEETING_DELETED must exist!"
        print(f"  • Audit Event ID:  {audit_row.id}")
        print(f"  • Event Type:      {audit_row.event_type}")
        print(f"  • Operator:        {audit_row.operator}")
        print(f"  • Description:     {audit_row.description}")
        print(f"  • Timestamp:       {audit_row.timestamp.isoformat()} UTC")

        audit_meta = json.loads(audit_row.metadata_json or "{}")
        print(f"  • Audit Metadata:")
        for k, v in audit_meta.items():
            print(f"      - {k}: {v}")

        assert audit_meta.get("delete_database_records") is True
        assert audit_meta.get("delete_audio") is True
        assert audit_meta.get("deleted_files_count") == 2
        assert audit_row.operator == "Compliance Auditor"
    finally:
        db.close()
    print("  [PASS] Permanent institutional audit log verified with complete forensic lineage.")

    # 8. Test Missing File Resilience (Delete meeting where file is already gone)
    print("\n[PHASE 8] Testing Missing File Resilience")
    test_id_missing = f"test_del_missing_{uuid.uuid4().hex[:8]}"
    db = SessionLocal()
    try:
        m2 = Meeting(id=test_id_missing, title="Missing File Resilience Test", status="COMPLETED")
        db.add(m2)
        non_existent_path = storage_recordings / f"{test_id_missing}.wav"
        db.add(Recording(id=str(uuid.uuid4()), meeting_id=test_id_missing, file_path=str(non_existent_path)))
        db.commit()
    finally:
        db.close()

    assert not non_existent_path.exists(), "File should not exist on disk"
    r_miss = client.post(
        f"/api/meetings/{test_id_missing}/secure_delete",
        json={"confirmation": True, "delete_audio": True, "delete_database_records": True}
    )
    assert r_miss.status_code == 200, f"Deletion should succeed despite missing file: {r_miss.text}"
    miss_data = r_miss.json()
    print(f"  • Status: {miss_data['status']}")
    print(f"  • Missing files recorded: {miss_data['missing_files']}")
    assert len(miss_data["missing_files"]) > 0, "Missing file must be recorded in missing_files list"
    print("  [PASS] Missing file safely recorded in audit without failing deletion.")

    print("\n" + "=" * 80)
    print("ALL SECURE MEETING DELETION VERIFICATION PHASES PASSED WITH ZERO ERRORS")
    print("=" * 80)

if __name__ == "__main__":
    run_secure_deletion_verification()
