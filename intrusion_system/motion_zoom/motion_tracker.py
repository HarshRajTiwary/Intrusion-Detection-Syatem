"""Motion Target Tracker with Temporal Persistence and Transient Noise Filtering.

Monitors overview motion independently of person detection, filters isolated noise
and sudden illumination flashes, maintains temporal persistence across consecutive frames,
and tracks moving regions with centroid and bounding box calculations.
"""

from dataclasses import dataclass, field
import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from intrusion_system.detection.motion_detector import MotionResult, MotionROI


@dataclass
class MotionTarget:
    """Represents a localized moving target tracked over time."""
    target_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixel coordinates
    center: Tuple[float, float]               # (cx, cy)
    area: float
    motion_score: float
    consecutive_hits: int = 1
    total_hits: int = 1
    first_seen_time: float = field(default_factory=time.time)
    last_seen_time: float = field(default_factory=time.time)
    is_confirmed: bool = False
    cooldown_until: float = 0.0

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.last_seen_time - self.first_seen_time)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


def compute_iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
    """Computes Intersection over Union between two (x1, y1, x2, y2) boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h

    boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union_area = boxA_area + boxB_area - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


class MotionTargetTracker:
    """Tracks moving regions independently of semantic classification."""

    def __init__(
        self,
        min_motion_area: int = 800,
        temporal_persistence_frames: int = 3,
        cooldown_seconds: float = 5.0,
        max_flash_ratio: float = 0.85,
        iou_threshold: float = 0.20,
        max_coast_seconds: float = 1.5,
        max_tracking_duration_seconds: float = 10.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.min_motion_area = min_motion_area
        self.temporal_persistence_frames = max(1, temporal_persistence_frames)
        self.cooldown_seconds = cooldown_seconds
        self.max_flash_ratio = max_flash_ratio
        self.iou_threshold = iou_threshold
        self.max_coast_seconds = max_coast_seconds
        self.max_tracking_duration_seconds = max_tracking_duration_seconds
        self.logger = logger or logging.getLogger(__name__)

        self._next_target_id = 1
        self._targets: Dict[int, MotionTarget] = {}
        self._last_event_cooldowns: Dict[int, float] = {}  # target_id -> expiry timestamp
        self._last_timestamp: float = time.time()

    def update(
        self,
        motion_res: MotionResult,
        frame_width: int,
        frame_height: int,
        timestamp: Optional[float] = None,
    ) -> Tuple[Optional[MotionTarget], List[Tuple[float, float, float, float]]]:
        """Updates active motion tracks with new frame analysis.

        Returns:
            (confirmed_primary_target, all_detected_motion_bboxes)
        """
        now = timestamp if timestamp is not None else time.time()
        self._last_timestamp = now

        # 1. Filter sudden illumination shifts (headlights, cloud shadows)
        if motion_res.is_global_illumination_shift or motion_res.motion_score >= self.max_flash_ratio:
            self.logger.debug("Illumination flash detected (score=%.2f). Rejecting transient.", motion_res.motion_score)
            return None, []

        # 2. Filter camera slewing / pan motion
        if motion_res.is_camera_moving:
            return None, []

        # 3. Extract and filter valid motion ROIs
        valid_rois: List[MotionROI] = []
        all_bboxes: List[Tuple[float, float, float, float]] = []

        for roi in motion_res.rois:
            if roi.area >= self.min_motion_area:
                valid_rois.append(roi)
                all_bboxes.append((float(roi.x), float(roi.y), float(roi.x + roi.w), float(roi.y + roi.h)))

        # 4. Associate ROIs with existing tracks
        matched_target_ids = set()
        unmatched_rois = list(valid_rois)

        for roi in valid_rois:
            roi_bbox = (float(roi.x), float(roi.y), float(roi.x + roi.w), float(roi.y + roi.h))
            best_iou = 0.0
            best_id: Optional[int] = None

            for tid, target in self._targets.items():
                if tid in matched_target_ids:
                    continue
                iou = compute_iou(roi_bbox, target.bbox)
                # Centroid distance fallback if IoU is slight
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid
                elif best_iou < self.iou_threshold:
                    dist = math.hypot(roi.center_x - target.center[0], roi.center_y - target.center[1])
                    diag = math.hypot(target.width, target.height)
                    if dist < max(80.0, diag * 0.75):
                        best_iou = self.iou_threshold + 0.01
                        best_id = tid

            if best_id is not None and best_iou >= self.iou_threshold:
                target = self._targets[best_id]
                target.bbox = roi_bbox
                target.center = (roi.center_x, roi.center_y)
                target.area = roi.area
                target.motion_score = motion_res.motion_score
                target.consecutive_hits += 1
                target.total_hits += 1
                target.last_seen_time = now

                matched_target_ids.add(best_id)
                if roi in unmatched_rois:
                    unmatched_rois.remove(roi)

        # 5. Create new tracks for unmatched ROIs
        for roi in unmatched_rois:
            tid = self._next_target_id
            self._next_target_id += 1
            bbox = (float(roi.x), float(roi.y), float(roi.x + roi.w), float(roi.y + roi.h))
            new_target = MotionTarget(
                target_id=tid,
                bbox=bbox,
                center=(roi.center_x, roi.center_y),
                area=roi.area,
                motion_score=motion_res.motion_score,
                consecutive_hits=1,
                total_hits=1,
                first_seen_time=now,
                last_seen_time=now,
                is_confirmed=False,
            )
            self._targets[tid] = new_target

        # 6. Prune stale or expired tracks
        prune_ids = []
        for tid, target in self._targets.items():
            if now - target.last_seen_time > self.max_coast_seconds:
                prune_ids.append(tid)
            elif now - target.first_seen_time > self.max_tracking_duration_seconds:
                prune_ids.append(tid)

        for tid in prune_ids:
            del self._targets[tid]

        # 7. Identify confirmed targets meeting temporal persistence
        confirmed_candidates: List[MotionTarget] = []
        for tid, target in self._targets.items():
            if target.consecutive_hits >= self.temporal_persistence_frames:
                target.is_confirmed = True
                # Check cooldown to prevent repeated triggers
                cooldown_exp = self._last_event_cooldowns.get(tid, 0.0)
                if now >= cooldown_exp:
                    confirmed_candidates.append(target)

        # Select primary candidate (largest motion area closest to frame center)
        primary_target: Optional[MotionTarget] = None
        if confirmed_candidates:
            frame_cx, frame_cy = frame_width / 2.0, frame_height / 2.0
            confirmed_candidates.sort(
                key=lambda t: (
                    -t.area,
                    math.hypot(t.center[0] - frame_cx, t.center[1] - frame_cy)
                )
            )
            primary_target = confirmed_candidates[0]

        return primary_target, all_bboxes

    def record_trigger(
        self,
        target_id: int,
        cooldown_seconds: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        """Applies cooldown window to prevent repeated commands for this target."""
        cd = cooldown_seconds if cooldown_seconds is not None else self.cooldown_seconds
        ref_time = timestamp if timestamp is not None else self._last_timestamp
        self._last_event_cooldowns[target_id] = ref_time + cd

    def get_all_active_targets(self) -> List[MotionTarget]:
        return list(self._targets.values())

    def reset(self) -> None:
        self._targets.clear()
        self._last_event_cooldowns.clear()
