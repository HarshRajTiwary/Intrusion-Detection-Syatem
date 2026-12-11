"""Unit tests for the motion detection subsystem."""

import cv2
import numpy as np
import pytest

from intrusion_system.detection.motion_detector import MotionDetector


def test_motion_detector_static_scene():
    detector = MotionDetector(history=10, min_contour_area=200)
    # Feed 10 static background frames to initialize
    static_frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    for _ in range(10):
        res = detector.detect(static_frame)
    
    # 11th frame should have no motion
    res = detector.detect(static_frame)
    assert not res.has_motion
    assert len(res.rois) == 0
    assert not res.is_global_illumination_shift


def test_motion_detector_moving_object():
    detector = MotionDetector(history=20, min_contour_area=100)
    bg = np.full((240, 320, 3), 100, dtype=np.uint8)
    for _ in range(15):
        detector.detect(bg)

    # Introduce a prominent foreground rectangle
    fg = bg.copy()
    cv2.rectangle(fg, (50, 50), (120, 160), (240, 240, 240), -1)
    res = detector.detect(fg)

    assert res.has_motion
    assert len(res.rois) >= 1
    roi = res.rois[0]
    assert roi.w > 20 and roi.h > 20


def test_motion_detector_illumination_shift_rejection():
    detector = MotionDetector(history=20, min_contour_area=100, max_contour_area_ratio=0.7)
    bg = np.full((200, 200, 3), 50, dtype=np.uint8)
    for _ in range(10):
        detector.detect(bg)

    # Sudden bright flash changing 90% of frame
    flash = np.full((200, 200, 3), 240, dtype=np.uint8)
    res = detector.detect(flash)

    # Must be classified as global illumination shift, not a real target
    assert res.is_global_illumination_shift
    assert not res.has_motion
