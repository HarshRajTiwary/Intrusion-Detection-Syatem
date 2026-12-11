"""SQLite-backed event database for persistent, searchable surveillance records."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional


@dataclass
class EventRecord:
    """Surveillance intrusion event data model."""
    event_id: str
    timestamp_utc: str
    timestamp_local: str
    camera_id: str
    camera_model: str
    detection_class: str
    confidence: float
    track_id: int
    motion_score: float
    duration_seconds: float
    zone_name: str
    zoom_factor: float
    gimbal_yaw: float
    gimbal_pitch: float
    brightness: float
    contrast: float
    sharpness: float
    evidence_dir: str
    has_overview: bool = True
    has_crop: bool = True
    has_video: bool = False
    status: str = "CONFIRMED"
    error_message: Optional[str] = None


class EventDatabase:
    """Thread-safe SQLite database manager for intrusion events."""

    def __init__(self, db_path: str | Path, logger: Optional[logging.Logger] = None) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logger or logging.getLogger(__name__)
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _get_connection(self):
        """Commit/roll back each operation and always release the database handle."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=10000;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock:
            with self._get_connection() as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS events (
                        event_id TEXT PRIMARY KEY,
                        timestamp_utc TEXT NOT NULL,
                        timestamp_local TEXT NOT NULL,
                        camera_id TEXT NOT NULL,
                        camera_model TEXT NOT NULL,
                        detection_class TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        track_id INTEGER NOT NULL,
                        motion_score REAL NOT NULL,
                        duration_seconds REAL NOT NULL,
                        zone_name TEXT NOT NULL,
                        zoom_factor REAL NOT NULL,
                        gimbal_yaw REAL NOT NULL,
                        gimbal_pitch REAL NOT NULL,
                        brightness REAL NOT NULL,
                        contrast REAL NOT NULL,
                        sharpness REAL NOT NULL,
                        evidence_dir TEXT NOT NULL,
                        has_overview INTEGER NOT NULL,
                        has_crop INTEGER NOT NULL,
                        has_video INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        error_message TEXT
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp_utc);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_track ON events(track_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone_name);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_status ON events(status);")

    def insert_event(self, record: EventRecord) -> bool:
        """Inserts a new intrusion event record."""
        with self._lock:
            try:
                with self._get_connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO events (
                            event_id, timestamp_utc, timestamp_local, camera_id, camera_model,
                            detection_class, confidence, track_id, motion_score, duration_seconds,
                            zone_name, zoom_factor, gimbal_yaw, gimbal_pitch, brightness,
                            contrast, sharpness, evidence_dir, has_overview, has_crop, has_video,
                            status, error_message
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        );
                        """,
                        (
                            record.event_id,
                            record.timestamp_utc,
                            record.timestamp_local,
                            record.camera_id,
                            record.camera_model,
                            record.detection_class,
                            record.confidence,
                            record.track_id,
                            record.motion_score,
                            record.duration_seconds,
                            record.zone_name,
                            record.zoom_factor,
                            record.gimbal_yaw,
                            record.gimbal_pitch,
                            record.brightness,
                            record.contrast,
                            record.sharpness,
                            record.evidence_dir,
                            1 if record.has_overview else 0,
                            1 if record.has_crop else 0,
                            1 if record.has_video else 0,
                            record.status,
                            record.error_message,
                        ),
                    )
                return True
            except Exception as exc:
                self.logger.error("Failed to insert event %s: %s", record.event_id, exc)
                return False

    def update_status(self, event_id: str, status: str, error_msg: Optional[str] = None,
                      has_video: Optional[bool] = None) -> bool:
        """Updates event status and optional error message."""
        with self._lock:
            try:
                with self._get_connection() as conn:
                    cursor = conn.execute(
                        "UPDATE events SET status = ?, error_message = ?, "
                        "has_video = COALESCE(?, has_video) WHERE event_id = ?;",
                        (status, error_msg, None if has_video is None else int(has_video), event_id),
                    )
                return cursor.rowcount == 1
            except Exception as exc:
                self.logger.error("Failed updating status for %s: %s", event_id, exc)
                return False

    def get_event(self, event_id: str) -> Optional[dict[str, Any]]:
        """Fetches a single event by event_id."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT * FROM events WHERE event_id = ?;", (event_id,))
                row = cur.fetchone()
                return dict(row) if row else None

    def query_recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Queries recent events sorted chronologically descending."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT * FROM events ORDER BY timestamp_utc DESC LIMIT ?;", (limit,))
                return [dict(r) for r in cur.fetchall()]

    def count_events(self) -> int:
        """Returns total event count in the database."""
        with self._lock:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT COUNT(*) FROM events;")
                return int(cur.fetchone()[0])

    def query_retention_candidates(
        self, limit: int = 500, after: Optional[tuple[str, str]] = None,
        before: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Page through oldest eligible events without revisiting already-pruned media."""
        clauses = ["status NOT IN ('PRUNED_EMERGENCY', 'RECORDING')"]
        params: list[Any] = []
        if after is not None:
            clauses.append("(timestamp_utc > ? OR (timestamp_utc = ? AND event_id > ?))")
            params.extend((after[0], after[0], after[1]))
        if before is not None:
            clauses.append("timestamp_utc < ?")
            params.append(before)
        params.append(limit)
        with self._lock:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM events WHERE " + " AND ".join(clauses)
                    + " ORDER BY timestamp_utc, event_id LIMIT ?", params,
                ).fetchall()
                return [dict(row) for row in rows]

    def delete_event(self, event_id: str) -> None:
        """Remove a record only after its evidence has been safely pruned."""
        with self._lock:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM events WHERE event_id = ?", (event_id,))

    def delete_events_older_than(self, cutoff_timestamp_utc: str) -> list[str]:
        """Deletes events older than cutoff and returns their event_ids and evidence_dirs."""
        with self._lock:
            dirs_to_clean: list[str] = []
            try:
                with self._get_connection() as conn:
                    cur = conn.execute(
                        "SELECT evidence_dir FROM events WHERE timestamp_utc < ?;",
                        (cutoff_timestamp_utc,),
                    )
                    dirs_to_clean = [row[0] for row in cur.fetchall()]
                    conn.execute("DELETE FROM events WHERE timestamp_utc < ?;", (cutoff_timestamp_utc,))
                return dirs_to_clean
            except Exception as exc:
                self.logger.error("Error deleting expired events: %s", exc)
                return []
