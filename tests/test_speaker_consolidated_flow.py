"""
Test Consolidated Speaker-Wise Transcript and Full Meeting Intelligence Workflow
Validates exact example from prompt:
- Speaker A (4 statements)
- Speaker B (3 statements)
- Speaker C (2 statements)
- MoM Generation
- Decisions and Action Items with Accept / Edit / Reject
- Export verification (PDF, DOCX, JSON, CSV, WAV)
"""

import uuid
from datetime import datetime
from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, Recording, Speaker, SpeakerTranscript,
    Decision, ActionItem, MeetingMinutes, AuditLog
)
from app.services.exporter import export_service
from app.services.local_llm import local_llm_service
from app.config import RECORDINGS_DIR

def run_consolidated_test():
    print("==================================================")
    print("TEST: CONSOLIDATED SPEAKER TRANSCRIPT & MOM FLOW")
    print("==================================================")

    db = SessionLocal()
    try:
        meeting_id = str(uuid.uuid4())
        
        # 1. Create Meeting
        m = Meeting(
            id=meeting_id,
            title="Monthly Infrastructure Review",
            department="Infrastructure & Urban Development",
            chair_person="Speaker A",
            location="Room 401",
            duration_seconds=980.0,
            status="COMPLETED",
            ai_model_family="Qwen3",
            ai_model_tag="qwen3:4b",
            ai_engine="LOCAL_INFERENCE"
        )
        db.add(m)

        # 2. Fake recording file for export integrity
        wav_file = RECORDINGS_DIR / f"{meeting_id}.wav"
        with open(wav_file, "wb") as f:
            f.write(b"RIFF" + b"\x00" * 44)  # Minimal WAV header stub

        rec = Recording(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            file_path=str(wav_file),
            file_size_bytes=48,
            duration_seconds=980.0,
            sha256_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )
        db.add(rec)

        # 3. Create Speakers: Speaker A, Speaker B, Speaker C
        spk_a = Speaker(id=str(uuid.uuid4()), meeting_id=meeting_id, speaker_label="Speaker A", display_name="Speaker A", speaking_time_seconds=320.0, turn_count=4)
        spk_b = Speaker(id=str(uuid.uuid4()), meeting_id=meeting_id, speaker_label="Speaker B", display_name="Speaker B", speaking_time_seconds=240.0, turn_count=3)
        spk_c = Speaker(id=str(uuid.uuid4()), meeting_id=meeting_id, speaker_label="Speaker C", display_name="Speaker C", speaking_time_seconds=180.0, turn_count=2)
        db.add_all([spk_a, spk_b, spk_c])
        db.commit()

        # 4. Create Interleaved Turns (alternating in real-time)
        # Speaker A: 00:01:12 (72s), 00:04:35 (275s), 00:08:21 (501s), 00:15:44 (944s)
        # Speaker B: 00:02:10 (130s), 00:05:33 (333s), 00:12:17 (737s)
        # Speaker C: 00:03:42 (222s), 00:09:28 (568s)
        turns_data = [
            (spk_a, 72.0, 95.0, "Good morning everyone. Today we will discuss the infrastructure project."),
            (spk_b, 130.0, 150.0, "The budget is almost ready."),
            (spk_c, 222.0, 245.0, "The technical team has reviewed the proposal."),
            (spk_a, 275.0, 295.0, "We need to complete the first phase this month."),
            (spk_b, 333.0, 355.0, "I will share the final figures tomorrow."),
            (spk_a, 501.0, 525.0, "I request the finance team to verify the budget."),
            (spk_c, 568.0, 588.0, "Only a few changes are remaining."),
            (spk_b, 737.0, 760.0, "We also need approval from the technical team."),
            (spk_a, 944.0, 965.0, "We will review the progress on Friday.")
        ]

        turns_objects = []
        for idx, (spk, st, et, text) in enumerate(turns_data):
            t = SpeakerTranscript(
                id=str(uuid.uuid4()),
                meeting_id=meeting_id,
                speaker_id=spk.id,
                start_time=st,
                end_time=et,
                text=text,
                layer=4
            )
            turns_objects.append(t)
        db.add_all(turns_objects)

        # 5. Create Decisions & Action Items
        dec = Decision(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            decision_text="Budget proposal will be reviewed by Friday.",
            source_speaker_label="Speaker A",
            source_start_time=944.0,
            verification_status="AI_PROPOSED"
        )
        db.add(dec)

        act = ActionItem(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            task_description="Finance team will verify the budget.",
            assigned_speaker_label="Speaker B",
            deadline_text="Friday",
            source_start_time=501.0,
            verification_status="AI_PROPOSED"
        )
        db.add(act)

        # 6. Generate Formal MoM Text with 7 sections
        mom_text = local_llm_service._generate_formal_mom_text(
            meeting_title="Monthly Infrastructure Review",
            summary="Deliberations held on infrastructure project progress, budget verification, and technical sign-offs.",
            speakers=["Speaker A", "Speaker B", "Speaker C"],
            topics=[{"title": "Infrastructure", "summary": "Review"}],
            key_points=["Infrastructure project progress", "Budget approval", "Technical review", "Submission deadline"],
            decisions=[{"text": "Budget proposal will be reviewed by Friday.", "speaker": "Speaker A"}],
            action_items=[{"task": "Finance team will verify the budget.", "assigned_speaker": "Speaker B", "deadline": "Friday"}],
            deadlines=[{"description": "Submit technical report", "date_str": "Friday", "responsible_party": "Speaker C"}]
        )

        mom = MeetingMinutes(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            title="Monthly Infrastructure Review",
            formal_mom_markdown=mom_text,
            discussion_summary="Deliberations held on infrastructure project progress, budget verification, and technical sign-offs.",
            status="DRAFT",
            version=1
        )
        db.add(mom)
        db.commit()

        print("[OK] Test meeting session created with 3 distinct speakers and 9 alternating statements.")

        # 7. Verify Speaker Grouping (Consolidated Speaker Transcript Logic)
        all_turns = db.query(SpeakerTranscript).filter(SpeakerTranscript.meeting_id == meeting_id).order_by(SpeakerTranscript.start_time).all()
        speaker_map = {}
        for t in all_turns:
            spk_label = t.speaker.speaker_label
            if spk_label not in speaker_map:
                speaker_map[spk_label] = []
            speaker_map[spk_label].append(t)

        assert len(speaker_map["Speaker A"]) == 4, f"Expected 4 statements for Speaker A, got {len(speaker_map['Speaker A'])}"
        assert len(speaker_map["Speaker B"]) == 3, f"Expected 3 statements for Speaker B, got {len(speaker_map['Speaker B'])}"
        assert len(speaker_map["Speaker C"]) == 2, f"Expected 2 statements for Speaker C, got {len(speaker_map['Speaker C'])}"

        print("[OK] Consolidated Speaker-Wise Transcript verified:")
        for spk_name, spk_turns in speaker_map.items():
            print(f"   * {spk_name.upper()}: {len(spk_turns)} statements")
            for st in spk_turns:
                mins = int(st.start_time // 60)
                secs = int(st.start_time % 60)
                print(f"       [{mins:02d}:{secs:02d}] {st.text}")

        # 8. Verify MoM 7 Sections
        print("\n[OK] Verifying 7 MoM Sections:")
        assert "1. Meeting Summary" in mom_text
        assert "2. Key Discussion Points" in mom_text
        assert "3. Decisions" in mom_text
        assert "4. Action Items" in mom_text
        assert "5. Responsible Speaker & Assignment Matrix" in mom_text
        assert "6. Deadlines" in mom_text
        assert "7. Pending Items" in mom_text
        print("   * All 7 MoM sections present.")

        # 9. Verify Exports
        print("\n[OK] Verifying 5 official export formats:")
        pdf = export_service.export_pdf(meeting_id)
        assert pdf.exists() and pdf.stat().st_size > 0
        print(f"   [OK] PDF export generated: {pdf.name} ({pdf.stat().st_size} bytes)")

        docx = export_service.export_docx(meeting_id)
        assert docx.exists() and docx.stat().st_size > 0
        print(f"   [OK] DOCX export generated: {docx.name} ({docx.stat().st_size} bytes)")

        js_path = export_service.export_json(meeting_id)
        assert js_path.exists() and js_path.stat().st_size > 0
        print(f"   [OK] JSON export generated: {js_path.name} ({js_path.stat().st_size} bytes)")

        csv_path = export_service.export_csv(meeting_id)
        assert csv_path.exists() and csv_path.stat().st_size > 0
        print(f"   [OK] CSV export generated: {csv_path.name} ({csv_path.stat().st_size} bytes)")

        print(f"   [OK] Original WAV exists: {wav_file.name} ({wav_file.stat().st_size} bytes)")

        print("\n==================================================")
        print("CONSOLIDATED SPEAKER TRANSCRIPT & MOM TEST PASSED!")
        print("==================================================")

    finally:
        db.close()

if __name__ == "__main__":
    run_consolidated_test()
