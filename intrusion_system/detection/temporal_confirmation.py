"""Temporal confirmation state machine: filters transient noise and validates persistent human presence."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import time
from typing import Optional

from intrusion_system.detection.motion_detector import MotionResult
from intrusion_system.detection.tracker import TrackedTarget


class ConfirmationState(Enum):
    MOTION_CANDIDATE = "MOTION_CANDIDATE"
    PERSON_CANDIDATE = "PERSON_CANDIDATE"
    PERSON_CONFIRMED = "PERSON_CONFIRMED"
    EVIDENCE_CAPTURED = "EVIDENCE_CAPTURED"
    EVENT_CLOSED = "EVENT_CLOSED"
    REJECTED_TRANSIENT = "REJECTED_TRANSIENT"
    LOST_UNCONFIRMED = "LOST_UNCONFIRMED"
    UNCERTAIN = "UNCERTAIN"


@dataclass
class CandidateRecord:
    """Maintains lifecycle state for a candidate track."""
    track_id: int
    state: ConfirmationState
    first_detected_time: float
    last_detected_time: float
    consecutive_hits: int = 1
    total_hits: int = 1
    max_confidence: float = 0.0
    latest_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    has_motion_correlation: bool = False
    evidence_captured: bool = False
    event_id: Optional[str] = None
    class_name: str = "person"
    threat_category: str = "human"
    max_displacement: float = 0.0
    is_moving: bool = False
    is_stationary: bool = False
    is_observed: bool = True

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.last_detected_time - self.first_detected_time)


class TemporalConfirmationManager:
    """Manages multi-frame confirmation to prevent single-frame false positives."""

    def __init__(
        self,
        min_consecutive_detections: int = 3,
        min_duration_seconds: float = 0.5,
        max_coast_seconds: float = 1.5,
        require_motion_overlap: bool = True,
        logger: Optional[logging.Logger] = None,
        require_movement: bool = False,
    ) -> None:
        self.min_consecutive_detections = min_consecutive_detections
        self.min_duration_seconds = min_duration_seconds
        self.max_coast_seconds = max_coast_seconds
        self.require_motion_overlap = require_motion_overlap
        self.require_movement = require_movement
        self.logger = logger or logging.getLogger(__name__)

        self._candidates: dict[int, CandidateRecord] = {}

    def reset(self) -> None:
        self._candidates.clear()

    def mark_evidence_captured(self, track_id: int, event_id: str) -> None:
        """Transitions candidate state to EVIDENCE_CAPTURED."""
        if track_id in self._candidates:
            cand = self._candidates[track_id]
            cand.state = ConfirmationState.EVIDENCE_CAPTURED
            cand.evidence_captured = True
            cand.event_id = event_id

    def update(
        self,
        tracks: list[TrackedTarget],
        motion_result: Optional[MotionResult] = None,
        timestamp: Optional[float] = None,
    ) -> list[CandidateRecord]:
        """Evaluates tracks against temporal confirmation rules."""
        now = timestamp if timestamp is not None else time.time()
        observed_track_ids = {t.track_id for t in tracks if t.time_since_update == 0}
        for cand in self._candidates.values():
            cand.is_observed = False
            if cand.track_id not in observed_track_ids:
                cand.consecutive_hits = 0

        # Update active tracks
        for trk in tracks:
            # Predicted boxes are useful for association, but are not observations.
            if trk.time_since_update != 0:
                continue
            tid = trk.track_id
            has_motion_overlap = False
            if motion_result is not None and motion_result.has_motion:
                x1, y1, x2, y2 = trk.bbox
                has_motion_overlap = any(
                    min(x2, roi.x + roi.w) > max(x1, roi.x)
                    and min(y2, roi.y + roi.h) > max(y1, roi.y)
                    for roi in motion_result.rois
                )
            previous = self._candidates.get(tid)
            if previous is not None and now - previous.last_detected_time > self.max_coast_seconds:
                # A retained tracker ID may be reacquired after temporal expiry.
                del self._candidates[tid]
            if tid not in self._candidates:
                # Initial candidate state
                cand = CandidateRecord(
                    track_id=tid,
                    state=ConfirmationState.PERSON_CANDIDATE,
                    first_detected_time=now,
                    last_detected_time=now,
                    consecutive_hits=1,
                    total_hits=1,
                    max_confidence=trk.confidence,
                    latest_bbox=trk.bbox,
                    has_motion_correlation=has_motion_overlap,
                    class_name=trk.class_name,
                    threat_category=trk.threat_category,
                    max_displacement=getattr(trk, "max_displacement", 0.0),
                    is_moving=getattr(trk, "is_moving", False),
                    is_stationary=getattr(trk, "is_stationary", False),
                )
                self._candidates[tid] = cand
            else:
                cand = self._candidates[tid]
                cand.class_name = trk.class_name
                cand.threat_category = trk.threat_category
                cand.last_detected_time = now
                cand.latest_bbox = trk.bbox
                cand.total_hits += 1
                cand.max_confidence = max(cand.max_confidence, trk.confidence)
                cand.max_displacement = getattr(trk, "max_displacement", 0.0)
                cand.is_moving = getattr(trk, "is_moving", False)
                cand.is_stationary = getattr(trk, "is_stationary", False)

                cand.consecutive_hits += 1

                if has_motion_overlap:
                    cand.has_motion_correlation = True
            cand.is_observed = True
            # Re-evaluate uncertain candidates when motion arrives. Stationary
            # candidates stay eligible so movement later can still confirm them.
            if cand.state in (ConfirmationState.PERSON_CANDIDATE, ConfirmationState.UNCERTAIN):
                movement_ok = not self.require_movement or (
                    not cand.is_stationary and (cand.is_moving or cand.max_displacement >= 25.0)
                )
                if (
                    cand.consecutive_hits >= self.min_consecutive_detections
                    and cand.duration_seconds >= self.min_duration_seconds
                    and movement_ok
                ):
                    if not self.require_motion_overlap or cand.has_motion_correlation:
                        cand.state = ConfirmationState.PERSON_CONFIRMED
                        self.logger.info("Track #%d CONFIRMED after %d hits over %.2fs",
                                         tid, cand.consecutive_hits, cand.duration_seconds)
                    else:
                        cand.state = ConfirmationState.UNCERTAIN

        # Handle inactive / coasting candidates
        for tid, cand in list(self._candidates.items()):
            if tid not in observed_track_ids:
                coast_time = now - cand.last_detected_time
                if coast_time > self.max_coast_seconds:
                    if cand.state in (ConfirmationState.PERSON_CONFIRMED, ConfirmationState.EVIDENCE_CAPTURED):
                        cand.state = ConfirmationState.EVENT_CLOSED
                        self.logger.info("Confirmed track #%d CLOSED (coasted %.1fs)", tid, coast_time)
                    elif cand.state == ConfirmationState.PERSON_CANDIDATE:
                        cand.state = ConfirmationState.REJECTED_TRANSIENT
                    elif cand.state == ConfirmationState.UNCERTAIN:
                        cand.state = ConfirmationState.LOST_UNCONFIRMED
                    
                    # Remove closed/rejected candidates after retention
                    if coast_time > self.max_coast_seconds * 3:
                        del self._candidates[tid]

        return list(self._candidates.values())

    def get_confirmed_candidates(self) -> list[CandidateRecord]:
        """Returns all candidates currently in PERSON_CONFIRMED state."""
        return [c for c in self._candidates.values()
                if c.state == ConfirmationState.PERSON_CONFIRMED and c.is_observed]
