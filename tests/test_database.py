"""
Test Suite: Database & Schema Layer Validation
"""

import unittest
import uuid
from datetime import datetime
from app.database import init_db
from app.database.connection import SessionLocal
from app.database.schema import (
    Meeting, Recording, Transcript, Speaker, SpeakerTranscript,
    Decision, ActionItem, MeetingMinutes, AuditLog, ModelRegistry
)

class TestDatabase(unittest.TestCase):
    def setUp(self):
        init_db()
        self.db = SessionLocal()

    def tearDown(self):
        self.db.close()

    def test_database_initialization_and_models(self):
        models = self.db.query(ModelRegistry).all()
        self.assertGreaterEqual(len(models), 3)
        keys = [m.model_key for m in models]
        self.assertIn("faster-whisper", keys)
        self.assertIn("pyannote", keys)
        self.assertIn("qwen3", keys)

    def test_meeting_and_layers_creation(self):
        meeting_id = str(uuid.uuid4())
        meeting = Meeting(
            id=meeting_id,
            title="Test Administrative Review",
            department="Ministry of Electronics & IT",
            chair_person="Director General",
            status="CREATED"
        )
        self.db.add(meeting)
        self.db.commit()

        # Layer 1: Recording
        rec = Recording(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            file_path="storage/recordings/test.wav",
            sha256_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            duration_seconds=120.0
        )
        self.db.add(rec)

        # Layer 2: Raw Transcript
        trans = Transcript(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            raw_text="The committee discussed the implementation roadmap.",
            detected_language="en",
            is_raw=True
        )
        self.db.add(trans)

        # Layer 3: Speaker
        spk = Speaker(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            speaker_label="Speaker A",
            display_name="Speaker A"
        )
        self.db.add(spk)

        # Layer 4: Speaker Aligned Transcript
        st = SpeakerTranscript(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            speaker_id=spk.id,
            start_time=0.0,
            end_time=5.0,
            text="The committee discussed the implementation roadmap.",
            layer=4
        )
        self.db.add(st)

        # Layer 5: Decision with Traceability
        dec = Decision(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            decision_text="Roadmap proposal is approved.",
            source_speaker_label="Speaker A",
            source_start_time=0.0,
            source_end_time=5.0,
            verification_status="PROPOSED"
        )
        self.db.add(dec)

        # Layer 6: Action Item
        act = ActionItem(
            id=str(uuid.uuid4()),
            meeting_id=meeting_id,
            task_description="Circulate approved roadmap by Friday.",
            assigned_speaker_label="Speaker A",
            deadline_text="Friday",
            verification_status="PROPOSED"
        )
        self.db.add(act)

        self.db.commit()

        # Query back and verify
        fetched = self.db.query(Meeting).filter(Meeting.id == meeting_id).first()
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.recording.duration_seconds, 120.0)
        self.assertEqual(len(fetched.speakers), 1)
        self.assertEqual(len(fetched.decisions), 1)
        self.assertEqual(len(fetched.action_items), 1)

        # Cleanup
        self.db.delete(fetched)
        self.db.commit()

if __name__ == "__main__":
    unittest.main()
