"""Regression tests for async persistence, batched gallery pruning, and motion fallback gating."""

from __future__ import annotations

import csv
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from intrusion_system.detection.motion_detector import MotionDetector, MotionROI
from intrusion_system.detection.person_detector import (
    Detection,
    YOLOv8PersonDetector,
    apply_motion_guided_slicing,
)
from intrusion_system.detection.temporal_confirmation import CandidateRecord, ConfirmationState
from intrusion_system.events.database import EventDatabase, EventRecord
from intrusion_system.events.event_manager import EventManager
from intrusion_system.events.evidence_writer import EvidenceWriter, render_live_dashboard_html
from intrusion_system.events.retention import RetentionManager, StorageStatus


def test_apply_motion_guided_slicing_respects_emit_motion_fallback():
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    rois = [MotionROI(40, 40, 40, 40, 1600.0, 60.0, 60.0)]

    with_fallback = apply_motion_guided_slicing(
        frame=frame,
        detections=[],
        motion_rois=rois,
        max_motion_slices=1,
        infer_crop_fn=lambda crop, px1, py1, scale: [],
        emit_motion_fallback=True,
    )
    assert len(with_fallback) == 1
    assert with_fallback[0].class_name == "moving_object"

    without_fallback = apply_motion_guided_slicing(
        frame=frame,
        detections=[],
        motion_rois=rois,
        max_motion_slices=1,
        infer_crop_fn=lambda crop, px1, py1, scale: [],
        emit_motion_fallback=False,
    )
    assert without_fallback == []


def test_yolo_person_only_disables_motion_fallback(monkeypatch):
    from contextlib import nullcontext
    import sys

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    det = YOLOv8PersonDetector.__new__(YOLOv8PersonDetector)
    det.model = MagicMock()
    det.target_classes = {"person"}
    det._allow_motion_targets = False
    det.max_motion_slices = 1
    det.imgsz = 320
    det.confidence_threshold = 0.35
    det.nms_iou_threshold = 0.45
    det.device = "cpu"
    det.yolo_class_ids = [0]
    import logging

    det.logger = logging.getLogger("test")
    det.model.predict.return_value = []

    rois = [MotionROI(40, 40, 40, 40, 1600.0, 60.0, 60.0)]
    res = det.detect(np.zeros((200, 200, 3), dtype=np.uint8), rois)
    assert res.detections == []
    assert det.model.predict.call_count == 2


def test_batched_retention_rewrites_gallery_once(tmp_path):
    db = EventDatabase(tmp_path / "events.db")
    ev_dir = tmp_path / "events"
    gallery = tmp_path / "gallery"
    writer = EvidenceWriter(base_dir=ev_dir, record_video_clips=False, detected_intruder_dir=gallery)
    ret = RetentionManager(
        database=db,
        evidence_dir=ev_dir,
        max_storage_usage_percent=80.0,
        min_free_space_mb=100.0,
        gallery_cleanup=writer.prune_gallery_event,
    )
    mgr = EventManager(db, writer, ret, cooldown_seconds=0.0, post_event_seconds=0.0)
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    ids = []
    try:
        for idx in range(5):
            cand = CandidateRecord(
                track_id=idx + 1,
                state=ConfirmationState.PERSON_CONFIRMED,
                first_detected_time=float(idx),
                last_detected_time=float(idx) + 1.0,
                latest_bbox=(5.0, 5.0, 30.0, 40.0),
                max_confidence=0.9,
            )
            evt_id = mgr.trigger_intrusion_event(cand, None, frame)
            assert evt_id is not None
            ids.append(evt_id)
    finally:
        mgr.close()

    low = StorageStatus(1000, 950, 50, 95.0, 50.0, is_critical=False, is_warning=True)
    ok = StorageStatus(1000, 500, 500, 50.0, 500.0, is_critical=False, is_warning=False)

    # First check triggers warning, then prunes 4 events (5 checks: 4 low + 1 ok)
    statuses = [low, low, low, low, low, ok, ok]
    with patch.object(ret, "check_storage", side_effect=statuses), patch.object(
        writer, "_rewrite_csv_atomic", wraps=writer._rewrite_csv_atomic
    ) as csv_spy, patch.object(
        writer, "_update_dashboard_html", wraps=writer._update_dashboard_html
    ) as dash_spy:
        assert ret.enforce_disk_budget() is True
        assert csv_spy.call_count == 1
        assert dash_spy.call_count == 1

    with (gallery / "intruder_log.csv").open(newline="", encoding="utf-8") as f:
        remaining = list(csv.DictReader(f))
    assert [r["Event_ID"] for r in remaining] == [ids[-1]]
    html = render_live_dashboard_html(gallery)
    assert "Showing 1 recent event" in html


def test_async_event_manager_nonblocking_and_flushes_on_close(tmp_path):
    db = EventDatabase(tmp_path / "events.db")
    ev_dir = tmp_path / "events"
    gallery = tmp_path / "gallery"
    writer = EvidenceWriter(
        base_dir=ev_dir,
        record_video_clips=False,
        detected_intruder_dir=gallery,
        async_dashboard_refresh=True,
        dashboard_debounce_seconds=0.1,
    )
    ret = RetentionManager(db, ev_dir, min_free_space_mb=0.0, max_storage_usage_percent=100.0)
    mgr = EventManager(db, writer, ret, cooldown_seconds=1.0, post_event_seconds=0.0, async_persistence=True)

    original_save = writer.save_event_evidence

    def slow_save(*args, **kwargs):
        time.sleep(0.15)
        return original_save(*args, **kwargs)

    frame = np.full((64, 64, 3), 90, dtype=np.uint8)
    cand = CandidateRecord(
        track_id=42,
        state=ConfirmationState.PERSON_CONFIRMED,
        first_detected_time=0.0,
        last_detected_time=1.0,
        latest_bbox=(10.0, 10.0, 40.0, 50.0),
        max_confidence=0.91,
    )
    try:
        with patch.object(writer, "save_event_evidence", side_effect=slow_save):
            t0 = time.perf_counter()
            evt_id = mgr.trigger_intrusion_event(cand, None, frame)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert evt_id is not None
            assert dt_ms < 100.0
    finally:
        mgr.close()

    rec = db.get_event(evt_id)
    assert rec is not None
    assert rec["status"] == "EVIDENCE_CAPTURED"
    assert (gallery / "live_dashboard.html").exists()
    assert (gallery / "index.html").exists()


def test_motion_detector_resize_before_grayscale():
    det = MotionDetector(history=20, warmup_frames=5, analysis_width=200, min_contour_area=100)
    bg = np.full((480, 640, 3), 80, dtype=np.uint8)
    for _ in range(15):
        det.detect(bg)
    fg = bg.copy()
    fg[100:250, 200:350] = 220
    res = det.detect(fg)
    assert res.has_motion is True
    assert len(res.rois) >= 1
