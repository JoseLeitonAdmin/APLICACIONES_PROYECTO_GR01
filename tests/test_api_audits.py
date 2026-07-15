"""Unit tests for the FastAPI audits endpoints."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

# Mock out heavy image processing dependencies before importing app.api
sys.modules["cv2"] = MagicMock()
sys.modules["numpy"] = MagicMock()
sys.modules["PIL"] = MagicMock()
sys.modules["ultralytics"] = MagicMock()

import unittest
import tempfile
from pathlib import Path

# fastapi must be installed in .venv
from fastapi.testclient import TestClient

from app.api import create_app
from app.infrastructure.database import AuditRepository


class TestApiAudits(unittest.TestCase):
    """Tests `/api/audits` endpoints in the FastAPI application."""

    def setUp(self) -> None:
        self.temp_db = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self.db_path = Path(self.temp_db.name)
        
        # Override the database path used by the repository
        self.repo = AuditRepository(self.db_path)
        self.repo.init_db()
        
        # Inject the mock DB path into AuditRepository instantiation (monkeypatch)
        self._orig_init = AuditRepository.__init__
        db_path = self.db_path
        def mock_init(repo_self, path=None):
            repo_self.db_path = db_path
        AuditRepository.__init__ = mock_init

        # Create FastAPI TestClient
        self.app = create_app()
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        AuditRepository.__init__ = self._orig_init
        self.temp_db.close()
        if self.db_path.exists():
            self.db_path.unlink()

    def test_health_check(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_save_list_retrieve_delete_audit(self) -> None:
        # 1. Initially empty list
        response = self.client.get("/api/audits")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

        # 2. Save a new audit
        audit_data = {
            "id": "audit-id-999",
            "kind": "image",
            "file_name": "gondola.jpg",
            "created_at": "2026-07-15T13:00:00Z",
            "alert_count": 1,
            "event_count": 3,
            "payload": {"status": "all-good", "detections": []}
        }
        response = self.client.post("/api/audits", json=audit_data)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "success", "id": "audit-id-999"})

        # 3. List contains metadata (without payload)
        response = self.client.get("/api/audits")
        self.assertEqual(response.status_code, 200)
        records = response.json()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["id"], "audit-id-999")
        self.assertEqual(records[0]["kind"], "image")
        self.assertEqual(records[0]["file_name"], "gondola.jpg")
        self.assertEqual(records[0]["alert_count"], 1)
        self.assertEqual(records[0]["event_count"], 3)
        self.assertNotIn("payload", records[0])

        # 4. Get specific audit (with payload)
        response = self.client.get("/api/audits/audit-id-999")
        self.assertEqual(response.status_code, 200)
        retrieved = response.json()
        self.assertEqual(retrieved["id"], "audit-id-999")
        self.assertEqual(retrieved["payload"], {"status": "all-good", "detections": []})

        # 5. Delete specific audit
        response = self.client.delete("/api/audits/audit-id-999")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "deleted"})

        # 6. List is empty again
        response = self.client.get("/api/audits")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

    def test_save_audit_validation(self) -> None:
        # Missing required field
        invalid_data = {
            "id": "audit-id-invalid",
            "kind": "image"
            # file_name, created_at, payload missing
        }
        response = self.client.post("/api/audits", json=invalid_data)
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
