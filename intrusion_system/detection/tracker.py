"""Lightweight ByteTrack / SORT inspired multi-object person tracker."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Optional

import numpy as np

from intrusion_system.detection.person_detector import Detection


class TrackState(Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    DELETED = "deleted"


@dataclass
class TrackedTarget:
    """Tracks a single detected individual over time."""
    track_id: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    state: TrackState = TrackState.TENTATIVE
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    first_seen_time: float = field(default_factory=time.time)
    last_seen_time: float = field(default_factory=time.time)
    history: list[tuple[float, float]] = field(default_factory=list)  # Centroid history (x, y)
    class_name: str = "person"
    threat_category: str = "human"

    # Velocity estimates (dx, dy in pixels/sec)
    vx: float = 0.0
    vy: float = 0.0

    # Displacement and movement metrics (for stationary fixture rejection)
    initial_center: tuple[float, float] = (0.0, 0.0)
    max_displacement: float = 0.0
    net_displacement: float = 0.0
    is_moving: bool = False
    is_stationary: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.last_seen_time - self.first_seen_time)


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Computes Intersection over Union between two (x1, y1, x2, y2) bounding boxes."""
    x_left = max(box_a[0], box_b[0])
    y_top = max(box_a[1], box_b[1])
    x_right = min(box_a[2], box_b[2])
    y_bottom = min(box_a[3], box_b[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    box_a_area = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    box_b_area = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    union_area = float(box_a_area + box_b_area - intersection_area)
    if union_area <= 0.0:
        return 0.0
    return intersection_area / union_area


class PersonTracker:
    """Tracks detected people across frames using spatial IoU matching and velocity estimation."""

    def __init__(
        self,
        min_hits_to_confirm: int = 3,
        max_age: int = 30,
        iou_match_threshold: float = 0.3,
    ) -> None:
        self.min_hits_to_confirm = min_hits_to_confirm
        self.max_age = max_age
        self.iou_match_threshold = iou_match_threshold

        self._next_id = 1
        self._tracks: list[TrackedTarget] = []
        self._last_update_time: Optional[float] = None

    def reset(self) -> None:
        """Clears all active tracks."""
        self._tracks.clear()
        self._next_id = 1
        self._last_update_time = None

    def update(self, detections: list[Detection], timestamp: Optional[float] = None) -> list[TrackedTarget]:
        """Updates tracks with newly received detections."""
        now = timestamp if timestamp is not None else time.time()
        dt = max(0.0, now - self._last_update_time) if self._last_update_time is not None else 0.0
        self._last_update_time = now

        # Predict step: advance age and coast tracks
        for trk in self._tracks:
            trk.age += 1
            trk.time_since_update += 1
            # Extrapolate position with estimated velocity
            dx = trk.vx * dt
            dy = trk.vy * dt
            trk.bbox = (
                trk.bbox[0] + dx,
                trk.bbox[1] + dy,
                trk.bbox[2] + dx,
                trk.bbox[3] + dy,
            )

        # Match tracks to detections via greedy IoU assignment
        num_tracks = len(self._tracks)
        num_dets = len(detections)

        matched_tracks = set()
        matched_dets = set()

        if num_tracks > 0 and num_dets > 0:
            iou_matrix = np.zeros((num_tracks, num_dets), dtype=np.float32)
            for t_idx, trk in enumerate(self._tracks):
                for d_idx, det in enumerate(detections):
                    if trk.class_name == det.class_name or "moving" in trk.class_name or "moving" in det.class_name:
                        iou_matrix[t_idx, d_idx] = compute_iou(trk.bbox, det.bbox)

            # Greedy matching from highest IoU down
            while True:
                max_iou = np.max(iou_matrix)
                if max_iou < self.iou_match_threshold:
                    break
                t_idx, d_idx = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
                if max_iou <= 0.0:
                    break

                matched_tracks.add(t_idx)
                matched_dets.add(d_idx)

                # Update target
                trk = self._tracks[t_idx]
                det = detections[d_idx]
                self._apply_detection_to_track(trk, det, now)

                # Invalidate matched row and column
                iou_matrix[t_idx, :] = -1.0
                iou_matrix[:, d_idx] = -1.0

        # Second-stage matching: Match remaining unmatched tracks with unmatched detections via centroid distance
        unmatched_t = [t for t in range(num_tracks) if t not in matched_tracks]
        unmatched_d = [d for d in range(num_dets) if d not in matched_dets]

        for t_idx in unmatched_t:
            trk = self._tracks[t_idx]
            tcx, tcy = trk.center
            best_d_idx = None
            best_dist = 85.0  # max association distance in pixels

            for d_idx in unmatched_d:
                if d_idx in matched_dets:
                    continue
                det = detections[d_idx]
                if trk.class_name != det.class_name and "moving" not in trk.class_name and "moving" not in det.class_name:
                    continue
                dcx, dcy = det.center
                dist = np.hypot(tcx - dcx, tcy - dcy)
                if dist < best_dist:
                    best_dist = dist
                    best_d_idx = d_idx

            if best_d_idx is not None:
                matched_tracks.add(t_idx)
                matched_dets.add(best_d_idx)
                det = detections[best_d_idx]
                self._apply_detection_to_track(trk, det, now)

        # Unmatched detections initialize new tracks
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                cx, cy = det.center
                new_trk = TrackedTarget(
                    track_id=self._next_id,
                    bbox=det.bbox,
                    confidence=det.confidence,
                    class_name=det.class_name,
                    threat_category=getattr(det, "threat_category", "human"),
                    state=TrackState.TENTATIVE if self.min_hits_to_confirm > 1 else TrackState.CONFIRMED,
                    age=1,
                    hits=1,
                    time_since_update=0,
                    first_seen_time=now,
                    last_seen_time=now,
                    history=[(cx, cy)],
                    initial_center=(cx, cy),
                    max_displacement=0.0,
                    net_displacement=0.0,
                    is_moving=False,
                    is_stationary=False,
                )
                self._next_id += 1
                self._tracks.append(new_trk)

        # Unmatched tracks coast or transition to lost / deleted
        active_tracks: list[TrackedTarget] = []
        for t_idx, trk in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                if trk.time_since_update > 1:
                    trk.state = TrackState.LOST
                if trk.time_since_update > self.max_age:
                    trk.state = TrackState.DELETED
                    continue
            active_tracks.append(trk)

        self._tracks = active_tracks
        return self._tracks

    def _apply_detection_to_track(self, trk: TrackedTarget, det: Detection, now: float) -> None:
        """Applies matched detection to update position, velocity, and displacement metrics."""
        # Velocity must use the last observed position, not the extrapolated box.
        old_cx, old_cy = trk.history[-1] if trk.history else trk.center
        new_cx, new_cy = det.center
        dt = max(0.001, now - trk.last_seen_time)
        trk.vx = 0.7 * trk.vx + 0.3 * ((new_cx - old_cx) / dt)
        trk.vy = 0.7 * trk.vy + 0.3 * ((new_cy - old_cy) / dt)

        trk.bbox = det.bbox
        trk.confidence = det.confidence
        if "moving" not in det.class_name or "moving" in trk.class_name:
            trk.class_name = det.class_name
            trk.threat_category = getattr(det, "threat_category", "human")
        trk.hits += 1
        trk.time_since_update = 0
        trk.last_seen_time = now
        trk.history.append((new_cx, new_cy))
        if len(trk.history) > 60:
            trk.history.pop(0)

        # Displacement tracking against initial first seen position
        ix, iy = trk.initial_center
        trk.net_displacement = float(np.hypot(new_cx - ix, new_cy - iy))
        trk.max_displacement = max(trk.max_displacement, trk.net_displacement)

        speed = float(np.hypot(trk.vx, trk.vy))
        if trk.hits >= 4:
            # If after 4+ frames displacement remains negligible (<22 px) and speed low, it's a static background fixture
            if trk.max_displacement < 22.0 and speed < 12.0:
                trk.is_stationary = True
                trk.is_moving = False
            elif trk.max_displacement >= 25.0 or speed >= 14.0:
                trk.is_moving = True
                trk.is_stationary = False
        elif trk.max_displacement >= 25.0 or speed >= 18.0:
            trk.is_moving = True

        # Track persistence and the configurable intrusion movement rule are separate.
        if trk.hits >= self.min_hits_to_confirm:
            trk.state = TrackState.CONFIRMED
        else:
            trk.state = TrackState.TENTATIVE

    @property
    def active_tracks(self) -> list[TrackedTarget]:
        return [t for t in self._tracks if t.time_since_update <= 1]

    @property
    def confirmed_tracks(self) -> list[TrackedTarget]:
        return [t for t in self._tracks if t.state == TrackState.CONFIRMED and t.time_since_update == 0]
