"""Tests for storage constraints, full disks, and atomic write failure handling."""

from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from intrusion_system.events.database import EventDatabase, EventRecord
from intrusion_system.events.evidence_writer import EvidenceWriter
from intrusion_system.events.retention import RetentionManager, StorageStatus


def test_atomic_write_failure_cleanup():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ew = EvidenceWriter(base_dir=tmp, detected_intruder_dir=tmp / "gallery")

        # Mock exception in writing to verify cleanup
        with patch("cv2.imwrite", side_effect=RuntimeError("Disk I/O error")):
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            success = ew._atomic_save_image(tmp / "fail.jpg", img)
            assert success is False
            # Verify no corrupted file left behind
            assert not (tmp / "fail.jpg").exists()


def test_retention_emergency_pruning():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "test.db"
        ev_dir = tmp / "events"
        db = EventDatabase(db_path)
        ret = RetentionManager(
            database=db,
            evidence_dir=ev_dir,
            max_storage_usage_percent=80.0,
            min_free_space_mb=100.0,
        )

        # Create 3 mock event folders
        for i in range(3):
            folder = ev_dir / "2026-10-22" / f"EVT_{i}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "overview.jpg").write_text("test")
            db.insert_event(
                EventRecord(
                    event_id=f"EVT_{i}",
                    timestamp_utc=f"2026-10-22T10:0{i}:00Z",
                    timestamp_local=f"2026-10-22 10:0{i}:00",
                    camera_id="cam",
                    camera_model="siyi",
                    detection_class="person",
                    confidence=0.9,
                    track_id=i,
                    motion_score=0.1,
                    duration_seconds=1.0,
                    zone_name="zone",
                    zoom_factor=1.0,
                    gimbal_yaw=0.0,
                    gimbal_pitch=0.0,
                    brightness=100.0,
                    contrast=50.0,
                    sharpness=50.0,
                    evidence_dir=str(folder),
                )
            )

        assert db.count_events() == 3

        # Simulate low disk space triggers pruning
        mock_low_disk = StorageStatus(
            total_bytes=1000 * 1024 * 1024,
            used_bytes=950 * 1024 * 1024,
            free_bytes=50 * 1024 * 1024,
            used_percent=95.0,
            free_mb=50.0,
            is_critical=True,
            is_warning=True,
        )
        mock_ok_disk = StorageStatus(
            total_bytes=1000 * 1024 * 1024,
            used_bytes=500 * 1024 * 1024,
            free_bytes=500 * 1024 * 1024,
            used_percent=50.0,
            free_mb=500.0,
            is_critical=False,
            is_warning=False,
        )

        # Let check_storage return low disk first for budget check and first event, then ok
        with patch.object(ret, "check_storage", side_effect=[mock_low_disk, mock_low_disk, mock_ok_disk, mock_ok_disk]):
            ret.enforce_disk_budget()
            # EVT_0 (oldest) directory should have been removed
            assert not (ev_dir / "2026-10-22" / "EVT_0").exists()
