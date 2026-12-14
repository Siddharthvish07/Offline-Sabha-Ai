"""
Test Suite: Core Services, Diagnostics & Audit
"""

import unittest
import tempfile
from pathlib import Path
from app.database import init_db
from app.database.connection import SessionLocal
from app.services.system_health import system_health_service
from app.services.model_manager import model_manager
from app.core.security import SecurityManager
from app.core.audit import AuditService

class TestServices(unittest.TestCase):
    def setUp(self):
        init_db()
        self.db = SessionLocal()

    def tearDown(self):
        self.db.close()

    def test_system_health_diagnostics(self):
        health = system_health_service.run_full_diagnostics()
        self.assertIn("overall_status", health)
        self.assertIn("diagnostics", health)
        self.assertGreaterEqual(len(health["diagnostics"]), 7)

        # Check required components
        keys = [d["test_key"] for d in health["diagnostics"]]
        self.assertIn("microphone", keys)
        self.assertIn("storage", keys)
        self.assertIn("database", keys)
        self.assertIn("faster_whisper", keys)
        self.assertIn("pyannote", keys)
        self.assertIn("qwen", keys)

    def test_model_manager(self):
        models = model_manager.get_models_status()
        self.assertGreaterEqual(len(models), 3)

        check_res = model_manager.check_model("faster-whisper")
        self.assertEqual(check_res["status"], "INSTALLED")

    def test_security_sha256(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"SABHA_AI_FORENSIC_AUDIO_SAMPLE")
            temp_path = Path(f.name)

        sha = SecurityManager.calculate_file_sha256(temp_path)
        self.assertEqual(len(sha), 64)
        temp_path.unlink()

    def test_audit_logging(self):
        log_entry = AuditService.log_event(
            self.db,
            event_type="TEST_AUDIT_EVENT",
            description="Testing government audit logging.",
            operator="TEST_OFFICER"
        )
        self.assertIsNotNone(log_entry.id)
        self.assertEqual(log_entry.operator, "TEST_OFFICER")

if __name__ == "__main__":
    unittest.main()
