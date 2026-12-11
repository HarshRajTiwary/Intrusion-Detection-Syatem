"""Automated Unit & Integration Test Suite for Motion-Triggered Zoom & Capture Subsystem."""

import json
from pathlib import Path
import tempfile
import time
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from intrusion_system.camera.siyi_adapter import CameraStatus, SiyiAdapter
from intrusion_system.detection.motion_detector import MotionResult, MotionROI
from intrusion_system.imaging.image_quality import ImageQualityMetrics
from intrusion_system.motion_zoom.evidence_recorder import MotionEvidenceRecorder
from intrusion_system.motion_zoom.motion_tracker import (
    MotionTarget,
    MotionTargetTracker,
    compute_iou,
)
from intrusion_system.motion_zoom.zoom_capture_controller import (
    CaptureType,
    MotionZoomCaptureController,
    MotionZoomResult,
)


def test_iou_computation():
    boxA = (10.0, 10.0, 50.0, 50.0)
    boxB = (10.0, 10.0, 50.0, 50.0)
    assert compute_iou(boxA, boxB) == pytest.approx(1.0)

    boxC = (100.0, 100.0, 150.0, 150.0)
    assert compute_iou(boxA, boxC) == pytest.approx(0.0)


def test_motion_tracker_temporal_persistence_and_independence():
    """Validates that motion is tracked independently of persons and requires consecutive hits."""
    tracker = MotionTargetTracker(
        min_motion_area=500,
        temporal_persistence_frames=3,
        cooldown_seconds=2.0,
    )

    # Frame 1: Initial motion detection (1 hit)
    roi = MotionROI(x=100, y=100, w=50, h=80, area=4000.0, center_x=125.0, center_y=140.0)
    res1 = MotionResult(has_motion=True, motion_score=0.05, rois=[roi], motion_mask=np.zeros((480, 640), dtype=np.uint8))
    target1, all_b1 = tracker.update(res1, frame_width=640, frame_height=480, timestamp=1.0)
    assert target1 is None  # Not confirmed yet (requires 3 frames)
    assert len(all_b1) == 1

    # Frame 2: Second hit (2 hits)
    target2, _ = tracker.update(res1, frame_width=640, frame_height=480, timestamp=1.04)
    assert target2 is None  # Not confirmed yet

    # Frame 3: Third hit (3 hits -> Confirmed!)
    target3, _ = tracker.update(res1, frame_width=640, frame_height=480, timestamp=1.08)
    assert target3 is not None
    assert target3.target_id == 1
    assert target3.is_confirmed is True
    assert target3.consecutive_hits >= 3
    assert target3.center == (125.0, 140.0)
    assert target3.bbox == (100.0, 100.0, 150.0, 180.0)


def test_motion_tracker_noise_and_flash_rejection():
    """Validates filtering of isolated small noise and full-frame illumination flashes."""
    tracker = MotionTargetTracker(min_motion_area=800, max_flash_ratio=0.85)

    # Isolated noise below minimum area (e.g. 200 pixels)
    noise_roi = MotionROI(x=50, y=50, w=10, h=20, area=200.0, center_x=55.0, center_y=60.0)
    res_noise = MotionResult(has_motion=True, motion_score=0.001, rois=[noise_roi], motion_mask=np.zeros((480, 640), dtype=np.uint8))
    t_noise, b_noise = tracker.update(res_noise, 640, 480)
    assert t_noise is None
    assert len(b_noise) == 0  # Filtered out!

    # Transient illumination flash (headlights / cloud shadow)
    flash_roi = MotionROI(x=0, y=0, w=640, h=480, area=307200.0, center_x=320.0, center_y=240.0)
    res_flash = MotionResult(
        has_motion=True,
        motion_score=0.90,  # Exceeds max_flash_ratio 0.85
        rois=[flash_roi],
        motion_mask=np.zeros((480, 640), dtype=np.uint8),
        is_global_illumination_shift=True,
    )
    t_flash, b_flash = tracker.update(res_flash, 640, 480)
    assert t_flash is None
    assert len(b_flash) == 0  # Flash rejected!


def test_motion_tracker_cooldown_prevents_repeated_triggers():
    """Validates that cooldown suppresses duplicate triggers for the same motion target."""
    tracker = MotionTargetTracker(min_motion_area=500, temporal_persistence_frames=1, cooldown_seconds=2.0)
    roi = MotionROI(x=200, y=200, w=60, h=60, area=3600.0, center_x=230.0, center_y=230.0)
    res = MotionResult(has_motion=True, motion_score=0.05, rois=[roi], motion_mask=np.zeros((480, 640), dtype=np.uint8))

    # First trigger
    t1, _ = tracker.update(res, 640, 480, timestamp=10.0)
    assert t1 is not None
    tracker.record_trigger(t1.target_id, cooldown_seconds=2.0)

    # Subsequent frame within cooldown window
    t2, _ = tracker.update(res, 640, 480, timestamp=10.5)
    assert t2 is None  # Suppressed by cooldown!

    # Subsequent frame after cooldown expiration
    t3, _ = tracker.update(res, 640, 480, timestamp=12.5)
    assert t3 is not None  # Active again!


def test_siyi_optical_vs_digital_zoom_capability():
    """Validates that SIYI A8 mini explicitly reports optical zoom unsupported and digital zoom active."""
    adapter_a8 = SiyiAdapter(camera_model="siyi_a8_mini")
    assert adapter_a8.is_optical_zoom_supported() is False
    assert adapter_a8.is_digital_zoom_supported() is True

    adapter_zr10 = SiyiAdapter(camera_model="siyi_zr10")
    assert adapter_zr10.is_optical_zoom_supported() is True

    adapter_zr30 = SiyiAdapter(camera_model="siyi_zr30")
    assert adapter_zr30.is_optical_zoom_supported() is True


def test_overview_preservation_and_digital_crop_fallback():
    """Tests overview preservation, digital crop within bounds, and coordinate recalculation."""
    ctrl = MotionZoomCaptureController(siyi_adapter=None, max_zoom_factor=4.0)

    # Synthetic 640x480 frame with distinct visual patterns
    frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    cv2.rectangle(frame, (150, 120), (250, 300), (0, 255, 0), -1)

    target = MotionTarget(
        target_id=42,
        bbox=(150.0, 120.0, 250.0, 300.0),
        center=(200.0, 210.0),
        area=18000.0,
        motion_score=0.06,
        consecutive_hits=3,
    )

    result = ctrl.process_motion_event(
        current_frame=frame,
        target=target,
        timestamp_str="2026-10-22 12:00:00",
    )

    # 1. Overview image is preserved pristine
    assert result.overview_image.shape == (480, 640, 3)

    # 2. Digital crop fallback explicitly flagged
    assert result.capture_type == CaptureType.DIGITAL_CROP
    assert result.is_optical_zoom is False
    assert result.is_digital_crop is True

    # 3. Target crop is non-empty and within bounds
    assert result.detailed_image.size > 0
    dh, dw = result.detailed_image.shape[:2]
    assert dw > 0 and dh > 0
    assert dw <= 640 and dh <= 480

    # 4. Target coordinates recalculated on the cropped frame
    zx1, zy1, zx2, zy2 = result.zoomed_bbox
    assert zx1 >= 0.0 and zy1 >= 0.0
    assert zx2 <= float(dw) and zy2 <= float(dh)
    # Recalculated coordinates must differ from original overview coordinates
    assert result.zoomed_bbox != result.overview_bbox


def test_localization_failure_logged_not_fabricated():
    """Ensures that unresolvable degenerate targets are marked LOCALIZATION_FAILED without fabricating coordinates."""
    ctrl = MotionZoomCaptureController(siyi_adapter=None)
    frame = np.full((480, 640, 3), 128, dtype=np.uint8)

    # Degenerate target with 0 width/height
    degenerate_target = MotionTarget(
        target_id=99,
        bbox=(100.0, 100.0, 101.0, 101.0),  # < 4 px
        center=(100.5, 100.5),
        area=1.0,
        motion_score=0.0001,
        consecutive_hits=1,
    )

    res = ctrl.process_motion_event(frame, degenerate_target)
    assert res.localization_status == "LOCALIZATION_FAILED"
    assert res.capture_type == CaptureType.OVERVIEW_ONLY


def test_evidence_recorder_atomic_and_metadata_completeness():
    """Validates atomic disk writes, unique folders, non-overwrite, and metadata schema."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        recorder = MotionEvidenceRecorder(
            base_dir=tmp_dir,
            camera_id="test_node_01",
            camera_model="siyi_a8_mini",
        )

        frame = np.full((480, 640, 3), 150, dtype=np.uint8)
        crop = np.full((120, 100, 3), 200, dtype=np.uint8)
        mask = np.full((480, 640), 255, dtype=np.uint8)

        quality = ImageQualityMetrics(brightness=115.0, contrast=45.0, sharpness=120.0, quality_label="GOOD")

        zoom_res = MotionZoomResult(
            overview_image=frame,
            detailed_image=crop,
            motion_mask_image=mask,
            overview_bbox=(100.0, 100.0, 200.0, 220.0),
            overview_center=(150.0, 160.0),
            zoomed_bbox=(10.0, 10.0, 90.0, 110.0),
            zoomed_center=(50.0, 60.0),
            localization_status="SUCCESS",
            capture_type=CaptureType.DIGITAL_CROP,
            is_optical_zoom=False,
            is_digital_crop=True,
            requested_zoom_factor=1.0,
            actual_zoom_factor=1.0,
            gimbal_yaw=0.0,
            gimbal_pitch=-15.0,
            camera_settle_time_seconds=0.0,
            autofocus_triggered=False,
            tracked_during_zoom=False,
            target_lost=False,
            reacquisition_attempted=False,
            image_quality=quality,
            person_evaluated=True,
            person_detected=False,
            person_confidence=0.0,
            person_bbox=None,
        )

        # First record
        meta1 = recorder.record_event(target_id=1, zoom_result=zoom_res, all_motion_regions=[(100.0, 100.0, 200.0, 220.0)])
        assert "event_id" in meta1
        event1_id = meta1["event_id"]

        # Check saved files
        assert "overview" in meta1["saved_files"]
        assert "detailed_target" in meta1["saved_files"]
        assert "metadata" in meta1["saved_files"]
        assert Path(meta1["saved_files"]["overview"]).exists()
        assert Path(meta1["saved_files"]["detailed_target"]).exists()
        assert Path(meta1["saved_files"]["metadata"]).exists()

        # Validate metadata fields
        with open(meta1["saved_files"]["metadata"], "r", encoding="utf-8") as f:
            loaded_meta = json.load(f)

        assert loaded_meta["event_type"] == "MOTION"
        assert loaded_meta["camera"]["optical_zoom_supported"] is False
        assert loaded_meta["camera"]["digital_zoom_supported"] is True
        assert loaded_meta["camera"]["capture_type"] == "DIGITAL_CROP"
        assert loaded_meta["motion"]["localization_status"] == "SUCCESS"
        assert loaded_meta["zoomed_target"]["is_recalculated"] is True
        assert loaded_meta["image_quality"]["quality_state"] == "GOOD"
        assert loaded_meta["person_detection"]["person_detected"] is False

        # Second record with same target_id (must generate unique folder, NEVER overwrite)
        meta2 = recorder.record_event(target_id=1, zoom_result=zoom_res)
        assert meta2["event_id"] != event1_id or meta2["saved_files"]["metadata"] != meta1["saved_files"]["metadata"]
        assert Path(meta1["saved_files"]["metadata"]).exists()
        assert Path(meta2["saved_files"]["metadata"]).exists()


def test_optical_zoom_tracking_and_loss_reacquisition():
    """Tests optical zoom target tracking, simulated loss during zoom, and bounded reacquisition."""
    ctrl = MotionZoomCaptureController(siyi_adapter=None, max_zoom_factor=2.0)

    # Template
    template = np.full((40, 30, 3), 200, dtype=np.uint8)
    cv2.circle(template, (15, 20), 8, (0, 0, 255), -1)

    # Zoomed frame with scaled template present
    zoomed_frame = np.full((480, 640, 3), 50, dtype=np.uint8)
    scaled_tpl = cv2.resize(template, (60, 80))
    zoomed_frame[200:280, 290:350] = scaled_tpl

    # Relocalization in zoomed frame
    bbox, ok = ctrl._relocalize_in_zoomed_frame(zoomed_frame, template, (100, 100, 130, 140), zoom_factor=2.0)
    assert ok is True
    # Bounding box should center around (290, 200, 350, 280)
    assert bbox[0] == pytest.approx(290.0, abs=15.0)
    assert bbox[1] == pytest.approx(200.0, abs=15.0)

    # Bounded reacquisition test
    bbox_reacq, reacq_ok = ctrl._bounded_reacquisition(zoomed_frame, scaled_tpl)
    assert reacq_ok is True
