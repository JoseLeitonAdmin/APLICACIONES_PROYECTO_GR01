"""Unit tests for the SQLite database manager."""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

from app.infrastructure.database import AuditRepository


class TestAuditRepository(unittest.TestCase):
    """Tests the AuditRepository class using an in-memory or temp SQLite db."""

    def setUp(self) -> None:
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self.db_path = Path(self.temp_db.name)
        self.repo = AuditRepository(self.db_path)
        self.repo.init_db()

    def tearDown(self) -> None:
        self.temp_db.close()
        if self.db_path.exists():
            self.db_path.unlink()

    def test_save_and_get_audit(self) -> None:
        payload = {
            "detections": [{"class_id": 39, "class_name": "bottle", "confidence": 0.8}],
            "inventory": {"items": [{"class_name": "bottle", "count": 1}]},
        }
        
        self.repo.save_audit(
            audit_id="test-id-1",
            kind="image",
            file_name="test_image.jpg",
            created_at="2026-07-15T12:00:00Z",
            alert_count=2,
            event_count=5,
            payload=payload,
        )
        
        # Verify listing metadata
        all_metadata = self.repo.get_all_metadata()
        self.assertEqual(len(all_metadata), 1)
        self.assertEqual(all_metadata[0]["id"], "test-id-1")
        self.assertEqual(all_metadata[0]["kind"], "image")
        self.assertEqual(all_metadata[0]["file_name"], "test_image.jpg")
        self.assertEqual(all_metadata[0]["alert_count"], 2)
        self.assertEqual(all_metadata[0]["event_count"], 5)
        self.assertNotIn("payload", all_metadata[0])  # List shouldn't contain payload

        # Verify get specific audit
        audit = self.repo.get_audit("test-id-1")
        self.assertIsNotNone(audit)
        self.assertEqual(audit["id"], "test-id-1")
        self.assertEqual(audit["payload"], payload)

    def test_delete_audit(self) -> None:
        self.repo.save_audit(
            audit_id="test-id-2",
            kind="video",
            file_name="test_video.mp4",
            created_at="2026-07-15T12:05:00Z",
            alert_count=0,
            event_count=0,
            payload={},
        )
        
        all_metadata = self.repo.get_all_metadata()
        self.assertEqual(len(all_metadata), 1)
        
        deleted = self.repo.delete_audit("test-id-2")
        self.assertTrue(deleted)
        
        all_metadata = self.repo.get_all_metadata()
        self.assertEqual(len(all_metadata), 0)
        
        # Delete non-existing ID should return False
        deleted_again = self.repo.delete_audit("test-id-2")
        self.assertFalse(deleted_again)

    def test_clear_all(self) -> None:
        self.repo.save_audit("1", "image", "img1.jpg", "2026", 0, 0, {})
        self.repo.save_audit("2", "video", "vid2.mp4", "2026", 1, 1, {})
        
        self.assertEqual(len(self.repo.get_all_metadata()), 2)
        
        self.repo.clear_all()
        self.assertEqual(len(self.repo.get_all_metadata()), 0)


if __name__ == "__main__":
    unittest.main()
