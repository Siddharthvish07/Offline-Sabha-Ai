"""
Test Suite: Document & Export Generation Validation
"""

import unittest
import uuid
from pathlib import Path
from app.database import init_db
from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, Recording, Speaker, SpeakerTranscript, Decision, ActionItem, MeetingMinutes
)
from app.services.exporter import export_service

class TestExport(unittest.TestCase):
    def setUp(self):
        init_db()
        self.db = SessionLocal()
        self.meeting_id = str(uuid.uuid4())

        # Setup test meeting with data
        meeting = Meeting(
            id=self.meeting_id,
            title="Joint Committee Hearing on Infrastructure",
            department="Department of Public Works",
            chair_person="Joint Secretary",
            duration_seconds=185.0
        )
        self.db.add(meeting)

        rec = Recording(
            id=str(uuid.uuid4()),
            meeting_id=self.meeting_id,
            file_path="storage/recordings/dummy.wav",
            sha256_hash="abc1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"
        )
        self.db.add(rec)

        spk1 = Speaker(id=str(uuid.uuid4()), meeting_id=self.meeting_id, speaker_label="Speaker A", display_name="Chairperson Sharma")
        spk2 = Speaker(id=str(uuid.uuid4()), meeting_id=self.meeting_id, speaker_label="Speaker B", display_name="Director Verma")
        self.db.add_all([spk1, spk2])

        t1 = SpeakerTranscript(id=str(uuid.uuid4()), meeting_id=self.meeting_id, speaker_id=spk1.id, start_time=0.0, end_time=10.0, text="We convene to review the corridor allocation.", layer=4)
        t2 = SpeakerTranscript(id=str(uuid.uuid4()), meeting_id=self.meeting_id, speaker_id=spk2.id, start_time=12.0, end_time=25.0, text="The revised cost estimate stands at forty crores.", layer=4)
        self.db.add_all([t1, t2])

        dec = Decision(
            id=str(uuid.uuid4()),
            meeting_id=self.meeting_id,
            decision_text="Allocation of forty crores sanctioned for phase 1.",
            source_speaker_label="Speaker A",
            source_start_time=12.0,
            source_end_time=25.0,
            verification_status="ACCEPTED"
        )
        self.db.add(dec)

        act = ActionItem(
            id=str(uuid.uuid4()),
            meeting_id=self.meeting_id,
            task_description="Submit formal tender notification.",
            assigned_speaker_label="Speaker B",
            assigned_name="Director Verma",
            deadline_text="15th of next month",
            verification_status="ACCEPTED"
        )
        self.db.add(act)

        mom = MeetingMinutes(
            id=str(uuid.uuid4()),
            meeting_id=self.meeting_id,
            title="Joint Committee Hearing on Infrastructure",
            discussion_summary="Committee reviewed Phase 1 corridor estimations and sanctioned project funds.",
            formal_mom_markdown="# Formal Minutes of Hearing\nSanction accorded.",
            status="APPROVED"
        )
        self.db.add(mom)
        self.db.commit()

    def tearDown(self):
        m = self.db.query(Meeting).filter(Meeting.id == self.meeting_id).first()
        if m:
            self.db.delete(m)
            self.db.commit()
        self.db.close()

    def test_pdf_export(self):
        pdf_path = export_service.export_pdf(self.meeting_id)
        self.assertTrue(pdf_path.exists())
        self.assertGreater(pdf_path.stat().st_size, 1000)  # Valid PDF size
        pdf_path.unlink()  # cleanup

    def test_docx_export(self):
        docx_path = export_service.export_docx(self.meeting_id)
        self.assertTrue(docx_path.exists())
        self.assertGreater(docx_path.stat().st_size, 1000)
        docx_path.unlink()

    def test_json_export(self):
        json_path = export_service.export_json(self.meeting_id)
        self.assertTrue(json_path.exists())
        self.assertGreater(json_path.stat().st_size, 100)
        json_path.unlink()

    def test_csv_export(self):
        csv_path = export_service.export_csv(self.meeting_id)
        self.assertTrue(csv_path.exists())
        self.assertGreater(csv_path.stat().st_size, 50)
        csv_path.unlink()

if __name__ == "__main__":
    unittest.main()
