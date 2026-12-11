"""Advanced motion detector with environmental noise rejection and illumination compensation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class MotionROI:
    """Bounding box and metrics for a detected motion region."""
    x: int
    y: int
    w: int
    h: int
    area: float
    center_x: float
    center_y: float


@dataclass
class MotionResult:
    """Outcome of motion analysis for a single frame."""
    has_motion: bool
    motion_score: float             # Fraction of frame area with significant motion
    rois: list[MotionROI]
    motion_mask: np.ndarray
    is_global_illumination_shift: bool = False
    is_camera_moving: bool = False


class MotionDetector:
    """Configurable background-subtraction motion detector with robust outdoor filtering."""

    def __init__(
        self,
        method: str = "mog2",
        history: int = 500,
        var_threshold: float = 25.0,
        detect_shadows: bool = True,
        min_contour_area: int = 800,
        max_contour_area_ratio: float = 0.85,
        vegetation_noise_filter: bool = True,
        camera_motion_compensation: bool = True,
        logger: Optional[logging.Logger] = None,
        warmup_frames: int = 10,
        analysis_width: int = 400,
    ) -> None:
        self.method = method.lower()
        self.history = history
        self.var_threshold = var_threshold
        self.detect_shadows = detect_shadows
        self.min_contour_area = min_contour_area
        self.max_contour_area_ratio = max_contour_area_ratio
        self.vegetation_noise_filter = vegetation_noise_filter
        self.camera_motion_compensation = camera_motion_compensation
        self.analysis_width = max(160, int(analysis_width))
        self.logger = logger or logging.getLogger(__name__)
        self.warmup_frames = max(0, int(warmup_frames))

        self._bg_subtractor = self._create_subtractor()
        self._prev_gray: Optional[np.ndarray] = None
        self._kernel_morph_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._kernel_morph_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self._suspended_frames_remaining = 0
        self._frames_seen = 0

    def _create_subtractor(self) -> cv2.BackgroundSubtractor:
        if self.method == "knn":
            return cv2.createBackgroundSubtractorKNN(
                history=self.history,
                dist2Threshold=self.var_threshold * 16.0,
                detectShadows=self.detect_shadows,
            )
        else:
            return cv2.createBackgroundSubtractorMOG2(
                history=self.history,
                varThreshold=self.var_threshold,
                detectShadows=self.detect_shadows,
            )

    def suspend_for_camera_move(self, frame_count: int = 15) -> None:
        """Suspends motion alerting while the camera is slewing or zooming."""
        self._suspended_frames_remaining = max(self._suspended_frames_remaining, frame_count)

    def reset_background(self) -> None:
        """Forces re-initialization of background model."""
        self._bg_subtractor = self._create_subtractor()
        self._prev_gray = None
        self._frames_seen = 0
        self._suspended_frames_remaining = 0

    def detect(self, frame: np.ndarray, exclusion_mask: Optional[np.ndarray] = None) -> MotionResult:
        """Processes a frame and returns motion regions filtered of environmental noise."""
        h, w = frame.shape[:2]
        total_pixels = h * w

        # Downscale before grayscale conversion to avoid 10x excess pixel work
        analysis_w = self.analysis_width
        scale = min(1.0, analysis_w / float(w))
        analysis_h = max(1, int(h * scale))
        actual_analysis_w = max(1, int(w * scale))
        scale_x = float(w) / float(actual_analysis_w)
        scale_y = float(h) / float(analysis_h)

        small = cv2.resize(frame, (actual_analysis_w, analysis_h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else frame
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        self._frames_seen += 1
        # Warmup period: allow MOG2 background subtractor to learn scene before generating motion alerts
        if self._frames_seen <= self.warmup_frames:
            self._bg_subtractor.apply(gray_small)
            empty_mask = np.zeros((h, w), dtype=np.uint8)
            return MotionResult(
                has_motion=False,
                motion_score=0.0,
                rois=[],
                motion_mask=empty_mask,
            )

        # 1. Camera pan/tilt motion detection via optical flow / phase correlation
        is_camera_moving = False
        if self._suspended_frames_remaining > 0:
            self._suspended_frames_remaining -= 1
            is_camera_moving = True
        elif self.camera_motion_compensation and self._prev_gray is not None:
            # Measure global motion using phase correlation
            if self._prev_gray.shape == gray_small.shape:
                shift, response = cv2.phaseCorrelate(
                    self._prev_gray.astype(np.float32),
                    gray_small.astype(np.float32),
                )
                shift_mag = np.hypot(shift[0] * scale_x, shift[1] * scale_y)
                if shift_mag > 3.0 and response > 0.4:
                    is_camera_moving = True
                    self.suspend_for_camera_move(3)

        self._prev_gray = gray_small

        if is_camera_moving:
            # Fast adapt background without generating motion alarms
            self._bg_subtractor.apply(gray_small, learningRate=0.2)
            empty_mask = np.zeros((h, w), dtype=np.uint8)
            return MotionResult(
                has_motion=False,
                motion_score=0.0,
                rois=[],
                motion_mask=empty_mask,
                is_camera_moving=True,
            )

        # 2. Background Subtraction
        fg_mask = self._bg_subtractor.apply(gray_small, learningRate=-1)

        # 3. Shadow removal (MOG2 marks shadows as 127)
        if self.detect_shadows:
            _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # 4. Apply exclusion mask (if configured)
        if exclusion_mask is not None:
            small_mask = cv2.resize(exclusion_mask, (actual_analysis_w, analysis_h)) if scale < 1.0 else exclusion_mask
            if small_mask.shape == fg_mask.shape:
                fg_mask = cv2.bitwise_and(fg_mask, cv2.bitwise_not(small_mask))

        # 5. Check for sudden full-frame illumination shifts (clouds, headlights)
        nonzero_count = cv2.countNonZero(fg_mask)
        motion_ratio = nonzero_count / float(actual_analysis_w * analysis_h)

        if motion_ratio >= self.max_contour_area_ratio:
            # Re-adapt background quickly to absorb lighting change
            self._bg_subtractor.apply(gray_small, learningRate=0.3)
            return MotionResult(
                has_motion=False,
                motion_score=motion_ratio,
                rois=[],
                motion_mask=cv2.resize(fg_mask, (w, h)),
                is_global_illumination_shift=True,
            )

        # 6. Morphological noise filtering: gentle 3x3 open followed by dilation preserves distant targets
        fg_cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._kernel_morph_open)
        fg_cleaned = cv2.dilate(fg_cleaned, self._kernel_morph_dilate, iterations=2)

        # 7. Contour extraction
        contours, _ = cv2.findContours(fg_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rois: list[MotionROI] = []
        scaled_min_area = max(18.0, self.min_contour_area * (scale * scale))

        raw_boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < scaled_min_area:
                continue

            bx, by, bw_c, bh_c = cv2.boundingRect(cnt)

            # Scale box back to full frame
            fx1 = max(0, int(bx * scale_x))
            fy1 = max(0, int(by * scale_y))
            fx2 = min(w, int((bx + bw_c) * scale_x))
            fy2 = min(h, int((by + bh_c) * scale_y))
            raw_boxes.append([fx1, fy1, fx2, fy2, area * (scale_x * scale_y)])

        # Merge close / overlapping motion boxes
        merged_boxes = []
        used = [False] * len(raw_boxes)
        for i in range(len(raw_boxes)):
            if used[i]:
                continue
            b1 = raw_boxes[i]
            cur_x1, cur_y1, cur_x2, cur_y2, cur_area = b1
            used[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(len(raw_boxes)):
                    if used[j]:
                        continue
                    b2 = raw_boxes[j]
                    # Check distance or overlap
                    margin = 25
                    if (cur_x1 - margin <= b2[2] and cur_x2 + margin >= b2[0] and
                        cur_y1 - margin <= b2[3] and cur_y2 + margin >= b2[1]):
                        cur_x1 = min(cur_x1, b2[0])
                        cur_y1 = min(cur_y1, b2[1])
                        cur_x2 = max(cur_x2, b2[2])
                        cur_y2 = max(cur_y2, b2[3])
                        cur_area += b2[4]
                        used[j] = True
                        changed = True
            merged_boxes.append((cur_x1, cur_y1, cur_x2 - cur_x1, cur_y2 - cur_y1, cur_area))

        for x, y, cw, ch, area in merged_boxes:
            rois.append(
                MotionROI(
                    x=x,
                    y=y,
                    w=cw,
                    h=ch,
                    area=area,
                    center_x=x + cw / 2.0,
                    center_y=y + ch / 2.0,
                )
            )

        has_motion = len(rois) > 0
        return MotionResult(
            has_motion=has_motion,
            motion_score=motion_ratio,
            rois=rois,
            motion_mask=fg_cleaned,
            is_global_illumination_shift=False,
            is_camera_moving=False,
        )
