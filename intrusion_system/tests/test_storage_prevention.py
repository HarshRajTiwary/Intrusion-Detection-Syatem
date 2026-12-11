"""Tests for disk exhaustion prevention: CloudUploader worker stability, recording cap, and hardlink pruning."""
from __future__ import annotations

import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from intrusion_system.events.cloud_uploader import CloudUploader
from intrusion_system.events.database import EventDatabase
from intrusion_system.events.evidence_writer import EvidenceWriter
from intrusion_system.events.retention import RetentionManager, StorageStatus
from scripts.run_siyi_live import AsyncVideoWriter


def test_cloud_uploader_survives_missing_file_and_deduplicates(tmp_path):
    f1 = tmp_path / "sample.jpg"
    f1.write_bytes(b"abc")

    uploader = CloudUploader(remote_base="gdrive:test", verify_uploads=False, delete_after_upload=True)
    # Enqueue same file twice; deduplication keeps 1 item
    assert uploader.enqueue_file(f1) is True
    assert uploader.enqueue_file(f1) is True
    assert uploader._queue.qsize() == 1

    # Remove file before worker processes it -> must NOT raise ValueError('task_done() called too many times')
    f1.unlink()
    uploader._rclone_bin = "/bin/true"
    uploader.start()
    try:
        assert uploader.wait_until_empty(timeout=3.0) is True
        assert uploader._thread.is_alive()
    finally:
        uploader.stop(wait_seconds=1.0)


def test_prune_gallery_event_removes_dated_hardlink_copy(tmp_path):
    writer = EvidenceWriter(base_dir=tmp_path / "events", record_video_clips=False, detected_intruder_dir=tmp_path / "gallery")
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    crop_path, overview_path = writer.save_instant_capture(frame)
    crop_name = Path(crop_path).name
    overview_name = Path(overview_path).name

    # Verify dated hardlink exists and shares inode
    date_part = crop_name.split("_")[1]
    dated_dir = writer.detected_intruder_dir / f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}"
    assert (dated_dir / crop_name).exists()
    assert (dated_dir / overview_name).exists()

    # Extract event_id from CSV
    csv_lines = (writer.detected_intruder_dir / "intruder_log.csv").read_text(encoding="utf-8").splitlines()
    event_id = csv_lines[1].split(",")[1]

    assert writer.prune_gallery_event(event_id) is True
    assert not Path(crop_path).exists()
    assert not Path(overview_path).exists()
    assert not (dated_dir / crop_name).exists()
    assert not (dated_dir / overview_name).exists()


def test_retention_prunes_orphaned_partials_and_enforces_recording_cap(tmp_path):
    db = EventDatabase(tmp_path / "events.db")
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    ev_dir = tmp_path / "events"
    ev_dir.mkdir()

    # Create orphaned stale partial and active partial
    stale_partial = rec_dir / ".old.partial.mp4"
    stale_partial.write_bytes(b"x" * 4096)
    old_ts = time.time() - 300
    os.utime(stale_partial, (old_ts, old_ts))

    active_partial = rec_dir / ".active.partial.mp4"
    active_partial.write_bytes(b"y" * 4096)

    # Create 3 completed 1 MB recordings with ascending timestamps
    files = []
    for i in range(3):
        p = rec_dir / f"picam_live_{i}.mp4"
        p.write_bytes(b"z" * (1024 * 1024))
        t = old_ts + i * 10
        os.utime(p, (t, t))
        files.append(p)

    # Cap at 1.5 MB -> oldest 2 completed files + stale partial should be removed, newest + active kept
    ret = RetentionManager(database=db, evidence_dir=ev_dir, recordings_dir=rec_dir, max_recordings_mb=1.5)
    deleted = ret.prune_recordings(active_partial=active_partial)
    assert deleted == 3
    assert not stale_partial.exists()
    assert active_partial.exists()
    assert not files[0].exists()
    assert not files[1].exists()
    assert files[2].exists()


def test_retention_disk_budget_prunes_recordings_when_warning(tmp_path):
    db = EventDatabase(tmp_path / "events.db")
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    ev_dir = tmp_path / "events"
    ev_dir.mkdir()
    old_rec = rec_dir / "picam_live_0.mp4"
    old_rec.write_bytes(b"a" * 2048)

    ret = RetentionManager(database=db, evidence_dir=ev_dir, recordings_dir=rec_dir, max_recordings_mb=100.0)
    low = StorageStatus(1000, 950, 50, 95.0, 50.0, is_critical=True, is_warning=True)
    ok = StorageStatus(1000, 500, 500, 50.0, 500.0, is_critical=False, is_warning=False)

    # check_storage calls: enforce_disk_budget -> enforce_recordings_budget(initial) -> loop iter 1 -> loop iter 2 -> post-rec check
    with patch.object(ret, "check_storage", side_effect=[low, low, low, ok, ok]):
        assert ret.enforce_disk_budget() is True
    assert not old_rec.exists()


def test_async_video_writer_rotates_segments(tmp_path):
    import cv2

    rec_dir = tmp_path / "recordings"
    finalized_list: list[Path] = []
    writer = AsyncVideoWriter(
        filename=str(rec_dir / ".unused.partial.mp4"),
        fourcc=cv2.VideoWriter_fourcc(*"mp4v"),
        fps=10.0,
        frame_size=(64, 48),
        segment_seconds=0.15,
        recordings_dir=rec_dir,
        prefix="test_cam",
        on_segment_finalized=finalized_list.append,
    )
    frame = np.full((48, 64, 3), 128, dtype=np.uint8)
    for _ in range(10):
        writer.write(frame)
        time.sleep(0.05)
    last = writer.release()

    assert len(finalized_list) >= 2
    assert last is not None and last.exists()
    assert not list(rec_dir.glob(".*.partial.mp4"))


def test_dashboard_recovers_after_nul_bytes_and_dated_fallback(tmp_path):
    from intrusion_system.events.evidence_writer import render_live_dashboard_html

    gallery = tmp_path / "gallery"
    writer = EvidenceWriter(base_dir=tmp_path / "events", record_video_clips=False, detected_intruder_dir=gallery)
    frame = np.full((32, 32, 3), 120, dtype=np.uint8)
    crop1, ov1 = writer.save_instant_capture(frame, class_name="person")

    # Simulate abrupt power-loss NUL corruption mid-CSV followed by a new valid capture
    log_file = gallery / "intruder_log.csv"
    with open(log_file, "ab") as f:
        f.write(b"\x00" * 64 + b"\n")
    crop2, ov2 = writer.save_instant_capture(frame, class_name="person")

    # Simulate root copy removed while dated copy remains
    Path(crop2).unlink()
    Path(ov2).unlink()

    html_out = render_live_dashboard_html(gallery)
    crop1_name = Path(crop1).name
    crop2_name = Path(crop2).name
    assert crop1_name in html_out
    assert crop2_name in html_out
    assert "Showing 2 recent events" in html_out
    # Second capture must resolve via its YYYY-MM-DD dated folder
    date_part = crop2_name.split("_")[1]
    dated_rel = f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]}/{crop2_name}"
    assert dated_rel in html_out


def test_gallery_cloud_sync_preserves_local_dashboard_files(tmp_path):
    import json
    from unittest.mock import MagicMock

    gallery = tmp_path / "gallery"
    uploader = CloudUploader(remote_base="gdrive:test_bucket", verify_uploads=True, delete_after_upload=True)

    def mock_run(cmd, *args, **kwargs):
        res = MagicMock()
        res.returncode = 0
        if "lsjson" in cmd:
            target_name = Path(cmd[-1]).name
            res.stdout = json.dumps([{"Path": target_name, "Size": 100}]).encode("utf-8")
        return res

    writer = EvidenceWriter(
        base_dir=tmp_path / "events",
        record_video_clips=False,
        detected_intruder_dir=gallery,
        cloud_sync_enabled=True,
    )
    frame = np.full((32, 32, 3), 120, dtype=np.uint8)
    with patch("intrusion_system.events.cloud_uploader.get_cloud_uploader", return_value=uploader):
        crop_path, ov_path = writer.save_instant_capture(frame, class_name="person")

    with patch.object(uploader, "_rclone_available", return_value=True), patch("subprocess.run", side_effect=mock_run):
        uploader.start()
        assert uploader.wait_until_empty(timeout=3.0) is True
        uploader.stop(wait_seconds=1.0)

    # Local gallery files must remain for dashboard rendering even with delete_after_upload=True
    assert Path(crop_path).exists()
    assert Path(ov_path).exists()
