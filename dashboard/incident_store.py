"""Small SQLite incident store for repeatable local RailSafe sessions."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class IncidentStore:
    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connect().close()

    @staticmethod
    def _create_schema(db: sqlite3.Connection) -> None:
        db.execute("""CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                frame INTEGER,
                timestamp TEXT NOT NULL,
                source TEXT,
                category TEXT NOT NULL,
                tracking_id TEXT,
                confidence REAL,
                distance_m REAL,
                ttc_s REAL,
                risk TEXT NOT NULL,
                braking_decision TEXT NOT NULL,
                reason TEXT NOT NULL,
                snapshot_path TEXT,
                bbox_json TEXT,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                resolved INTEGER NOT NULL DEFAULT 0
            )""")
        db.execute("CREATE INDEX IF NOT EXISTS incident_time_idx ON incidents(timestamp)")
        db.execute("CREATE INDEX IF NOT EXISTS incident_session_idx ON incidents(session_id)")
        db.execute("""CREATE TABLE IF NOT EXISTS detections (
                detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                frame INTEGER,
                source TEXT,
                category TEXT NOT NULL,
                tracking_id TEXT,
                confidence REAL,
                distance_m REAL,
                ttc_s REAL,
                risk TEXT NOT NULL,
                track_status TEXT,
                trajectory TEXT,
                bbox_json TEXT NOT NULL
            )""")
        db.execute("CREATE INDEX IF NOT EXISTS detections_time_idx ON detections(timestamp)")
        db.execute("CREATE INDEX IF NOT EXISTS detections_category_idx ON detections(category)")
        db.execute("""CREATE TABLE IF NOT EXISTS performance (
                performance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                source TEXT,
                frame INTEGER,
                fps REAL,
                latency_ms REAL,
                inference_ms REAL,
                cpu_percent REAL
            )""")
        db.execute("CREATE INDEX IF NOT EXISTS performance_time_idx ON performance(timestamp)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        version = int(db.execute("PRAGMA user_version").fetchone()[0])
        if version != self.SCHEMA_VERSION:
            self._create_schema(db)
            db.execute(f"PRAGMA user_version = {self.SCHEMA_VERSION}")
            db.commit()
        return db

    def add(self, record: dict[str, Any]) -> None:
        fields = (
            "incident_id", "session_id", "frame", "timestamp", "source", "category", "tracking_id",
            "confidence", "distance_m", "ttc_s", "risk", "braking_decision", "reason",
            "snapshot_path", "bbox_json",
        )
        with self._connect() as db:
            db.execute(
                f"INSERT OR IGNORE INTO incidents ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
                tuple(record.get(field) for field in fields),
            )

    def list(self, *, category: str | None = None, risk: str | None = None,
             start: str | None = None, end: str | None = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if category and category != "All":
            clauses.append("category = ?")
            params.append(category)
        if risk and risk != "All":
            clauses.append("risk = ?")
            params.append(risk)
        if start:
            clauses.append("date(timestamp) >= date(?)")
            params.append(start)
        if end:
            clauses.append("date(timestamp) <= date(?)")
            params.append(end)
        query = "SELECT * FROM incidents" + (" WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY timestamp DESC"
        with self._connect() as db:
            return [dict(row) for row in db.execute(query, params).fetchall()]

    def update(self, incident_id: str, *, acknowledged: bool | None = None, resolved: bool | None = None) -> None:
        assignments, values = [], []
        if acknowledged is not None:
            assignments.append("acknowledged = ?")
            values.append(int(acknowledged))
        if resolved is not None:
            assignments.append("resolved = ?")
            values.append(int(resolved))
        if not assignments:
            return
        values.append(incident_id)
        with self._connect() as db:
            db.execute(f"UPDATE incidents SET {', '.join(assignments)} WHERE incident_id = ?", values)

    def count(self) -> int:
        with self._connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM incidents").fetchone()[0])

    def add_detection(self, record: dict[str, Any]) -> None:
        fields = (
            "session_id", "timestamp", "frame", "source", "category", "tracking_id", "confidence",
            "distance_m", "ttc_s", "risk", "track_status", "trajectory", "bbox_json",
        )
        with self._connect() as db:
            db.execute(
                f"INSERT INTO detections ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
                tuple(record.get(field) for field in fields),
            )

    def list_detections(self, *, category: str | None = None,
                        start: str | None = None, end: str | None = None,
                        source: str | None = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if category and category != "All":
            clauses.append("category = ?")
            params.append(category)
        if start:
            clauses.append("date(timestamp) >= date(?)")
            params.append(start)
        if end:
            clauses.append("date(timestamp) <= date(?)")
            params.append(end)
        if source:
            clauses.append("source = ?")
            params.append(source)
        query = "SELECT * FROM detections" + (" WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY timestamp DESC"
        with self._connect() as db:
            return [dict(row) for row in db.execute(query, params).fetchall()]

    def add_performance(self, record: dict[str, Any]) -> None:
        fields = ("session_id", "timestamp", "source", "frame", "fps", "latency_ms", "inference_ms", "cpu_percent")
        with self._connect() as db:
            db.execute(
                f"INSERT INTO performance ({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
                tuple(record.get(field) for field in fields),
            )

    def list_performance(self, *, start: str | None = None, end: str | None = None) -> list[dict[str, Any]]:
        clauses, params = [], []
        if start:
            clauses.append("date(timestamp) >= date(?)")
            params.append(start)
        if end:
            clauses.append("date(timestamp) <= date(?)")
            params.append(end)
        query = "SELECT * FROM performance" + (" WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY timestamp DESC"
        with self._connect() as db:
            return [dict(row) for row in db.execute(query, params).fetchall()]
