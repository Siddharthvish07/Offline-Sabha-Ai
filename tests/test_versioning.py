"""
Test Suite: Application Versioning & Changelog Verification
"""

import re
import unittest
from pathlib import Path

import app
from app.config import APP_VERSION
from app.main import app as fastapi_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


class TestVersioning(unittest.TestCase):
    """Verify single-source-of-truth SemVer configuration and changelog entries."""

    def test_version_file_is_valid_semver(self):
        version_file = PROJECT_ROOT / "VERSION"
        self.assertTrue(version_file.exists(), "Root VERSION file must exist.")
        version_str = version_file.read_text(encoding="utf-8").strip()
        self.assertRegex(
            version_str,
            SEMVER_PATTERN,
            f"VERSION '{version_str}' must follow MAJOR.MINOR.PATCH format.",
        )

    def test_application_versions_match_version_file(self):
        expected = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(app.__version__, expected)
        self.assertEqual(APP_VERSION, expected)
        self.assertEqual(fastapi_app.version, expected)

    def test_changelog_documents_current_version_and_improvements(self):
        expected = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()
        changelog_path = PROJECT_ROOT / "CHANGELOG.md"
        self.assertTrue(changelog_path.exists(), "CHANGELOG.md must exist.")
        content = changelog_path.read_text(encoding="utf-8")

        self.assertIn(f"## [{expected}]", content)
        self.assertIn("New Features", content)
        self.assertIn("Improvements", content)
        self.assertIn("Bug Fixes", content)
        self.assertIn("Breaking Changes", content)
        self.assertIn("Pause", content)
        self.assertIn("Resume", content)
        self.assertIn("MoM", content)

    def test_versioning_guide_exists(self):
        guide_path = PROJECT_ROOT / "VERSIONING.md"
        self.assertTrue(guide_path.exists(), "VERSIONING.md must exist.")
        guide = guide_path.read_text(encoding="utf-8")
        self.assertIn("MAJOR", guide)
        self.assertIn("MINOR", guide)
        self.assertIn("PATCH", guide)


if __name__ == "__main__":
    unittest.main()
