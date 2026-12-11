"""Intrusion zone evaluation: handles polygonal boundaries, exclusion masks, and dwell times."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Optional

import cv2
import numpy as np

from intrusion_system.detection.temporal_confirmation import CandidateRecord
from intrusion_system.detection.tracker import TrackedTarget


@dataclass
class ZoneDefinition:
    """Surveillance zone polygon and operational rules."""
    name: str
    polygon: list[tuple[float, float]]      # Normalized (x, y) coordinates [0.0, 1.0]
    restricted: bool = True
    is_exclusion_mask: bool = False
    min_dwell_time_seconds: float = 0.5


@dataclass
class ZoneEvent:
    """Outcome of zone evaluation for a single confirmed target."""
    track_id: int
    zone_name: str
    is_intrusion: bool
    dwell_time_seconds: float
    point: tuple[float, float]              # Absolute (x, y)
    norm_point: tuple[float, float]         # Normalized (x, y)


def is_point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Ray casting algorithm to determine if a 2D point is inside a polygon."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        p1x, p1y = polygon[i]
        p2x, p2y = polygon[(i + 1) % n]
        if (p1y > y) != (p2y > y):
            x_cross = (p2x - p1x) * (y - p1y) / (p2y - p1y + 1e-12) + p1x
            if x < x_cross:
                inside = not inside
    return inside


class ZoneManager:
    """Evaluates tracked human targets against polygonal perimeter zones and exclusion areas."""

    def __init__(
        self,
        mode: str = "perimeter_only",
        zones: Optional[list[ZoneDefinition]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.mode = mode.lower()  # "perimeter_only" or "general"
        self.zones = zones or []
        self.logger = logger or logging.getLogger(__name__)

        # dwell_tracker: [track_id][zone_name] = start_timestamp
        self._dwell_tracker: dict[int, dict[str, float]] = {}
        # alert_history: set of (track_id, zone_name) that already triggered alerts
        self._alerted_pairs: set[tuple[int, str]] = set()

    def reset(self) -> None:
        self._dwell_tracker.clear()
        self._alerted_pairs.clear()

    def retain_tracks(self, active_ids: set[int]) -> None:
        self._dwell_tracker = {tid: zones for tid, zones in self._dwell_tracker.items() if tid in active_ids}
        self._alerted_pairs = {pair for pair in self._alerted_pairs if pair[0] in active_ids}

    def retry_alert(self, track_id: int, zone_name: str) -> None:
        """Allow an alert to be retried when its evidence could not be persisted."""
        self._alerted_pairs.discard((track_id, zone_name))

    def generate_exclusion_mask(self, width: int, height: int) -> Optional[np.ndarray]:
        """Creates a binary mask image where exclusion zones are painted 255."""
        exclusion_zones = [z for z in self.zones if z.is_exclusion_mask]
        if not exclusion_zones:
            return None

        mask = np.zeros((height, width), dtype=np.uint8)
        for z in exclusion_zones:
            pts = np.array(
                [[int(x * width), int(y * height)] for (x, y) in z.polygon],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [pts], 255)
        return mask

    def is_in_exclusion_zone(self, norm_x: float, norm_y: float) -> bool:
        """Checks if a point falls inside any configured exclusion mask."""
        for z in self.zones:
            if z.is_exclusion_mask and is_point_in_polygon((norm_x, norm_y), z.polygon):
                return True
        return False

    def evaluate_target(
        self,
        candidate: CandidateRecord,
        frame_width: int,
        frame_height: int,
        timestamp: Optional[float] = None,
    ) -> list[ZoneEvent]:
        """Evaluates a confirmed candidate against all active zones."""
        now = timestamp if timestamp is not None else time.time()
        if not candidate.is_observed:
            self._dwell_tracker.pop(candidate.track_id, None)
            return []
        tid = candidate.track_id
        x1, y1, x2, y2 = candidate.latest_bbox

        # Ground contact point (feet) is standard for security surveillance
        bx = (x1 + x2) / 2.0
        by = y2
        norm_x = max(0.0, min(1.0, bx / float(frame_width)))
        norm_y = max(0.0, min(1.0, by / float(frame_height)))

        # If point falls inside an exclusion zone, suppress entirely
        if self.is_in_exclusion_zone(norm_x, norm_y):
            self._dwell_tracker.pop(tid, None)
            return []

        if tid not in self._dwell_tracker:
            self._dwell_tracker[tid] = {}

        events: list[ZoneEvent] = []
        matching_zones = [z for z in self.zones if not z.is_exclusion_mask]

        if not matching_zones:
            # General person detection mode (no specific restricted zones defined)
            if self.mode == "general":
                is_new_alert = (tid, "general_scene") not in self._alerted_pairs
                if is_new_alert:
                    self._alerted_pairs.add((tid, "general_scene"))
                    events.append(
                        ZoneEvent(
                            track_id=tid,
                            zone_name="general_scene",
                            is_intrusion=True,
                            dwell_time_seconds=candidate.duration_seconds,
                            point=(bx, by),
                            norm_point=(norm_x, norm_y),
                        )
                    )
            return events

        # Evaluate against defined perimeter zones
        for zone in matching_zones:
            is_inside = is_point_in_polygon((norm_x, norm_y), zone.polygon)
            if is_inside:
                if zone.name not in self._dwell_tracker[tid]:
                    self._dwell_tracker[tid][zone.name] = now

                dwell = now - self._dwell_tracker[tid][zone.name]
                if zone.restricted and dwell >= zone.min_dwell_time_seconds:
                    if (tid, zone.name) not in self._alerted_pairs:
                        self._alerted_pairs.add((tid, zone.name))
                        events.append(
                            ZoneEvent(
                                track_id=tid,
                                zone_name=zone.name,
                                is_intrusion=True,
                                dwell_time_seconds=dwell,
                                point=(bx, by),
                                norm_point=(norm_x, norm_y),
                            )
                        )
            else:
                # Target exited zone
                if zone.name in self._dwell_tracker[tid]:
                    del self._dwell_tracker[tid][zone.name]

        # In general surveillance mode, report all confirmed targets even if outside perimeter polygon
        if self.mode == "general" and not events:
            is_new_alert = (tid, "general_scene") not in self._alerted_pairs
            if is_new_alert:
                self._alerted_pairs.add((tid, "general_scene"))
                events.append(
                    ZoneEvent(
                        track_id=tid,
                        zone_name="general_scene",
                        is_intrusion=True,
                        dwell_time_seconds=candidate.duration_seconds,
                        point=(bx, by),
                        norm_point=(norm_x, norm_y),
                    )
                )

        return events
