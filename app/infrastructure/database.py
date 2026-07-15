"""SQLite database manager for persisting audit history."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class AuditRepository:
    """Manages the audits table in a local SQLite database."""

    def __init__(self, db_path: Path = Path("retail_monitor.db")) -> None:
        self.db_path = db_path

    def init_db(self) -> None:
        """Initialize the database and create the audits table if it doesn't exist."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS audits (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    alert_count INTEGER DEFAULT 0,
                    event_count INTEGER DEFAULT 0,
                    payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_audit(
        self,
        audit_id: str,
        kind: str,
        file_name: str,
        created_at: str,
        alert_count: int,
        event_count: int,
        payload: dict[str, Any],
    ) -> None:
        """Save a new audit record to the database."""
        payload_str = json.dumps(payload, ensure_ascii=False)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO audits (
                    id, kind, file_name, created_at, alert_count, event_count, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (audit_id, kind, file_name, created_at, alert_count, event_count, payload_str),
            )
            conn.commit()

    def get_all_metadata(self) -> list[dict[str, Any]]:
        """Get list of all audit records excluding the heavy payload field."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, kind, file_name, created_at, alert_count, event_count
                FROM audits
                ORDER BY created_at DESC
                """
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_audit(self, audit_id: str) -> dict[str, Any] | None:
        """Get a single audit record with its full payload."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, kind, file_name, created_at, alert_count, event_count, payload
                FROM audits
                WHERE id = ?
                """,
                (audit_id,),
            )
            row = cursor.fetchone()
            if row is None:
                return None
            
            result = dict(row)
            try:
                result["payload"] = json.loads(result["payload"])
            except (TypeError, ValueError):
                result["payload"] = {}
            return result

    def delete_audit(self, audit_id: str) -> bool:
        """Delete an audit record by ID. Returns True if deleted."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM audits WHERE id = ?", (audit_id,))
            conn.commit()
            return cursor.rowcount > 0

    def clear_all(self) -> None:
        """Clear all records from the audits table."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM audits")
            conn.commit()
