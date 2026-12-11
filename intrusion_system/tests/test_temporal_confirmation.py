"""Unit tests for temporal confirmation state transitions."""

import pytest

from intrusion_system.detection.temporal_confirmation import (
    ConfirmationState,
    TemporalConfirmationManager,
)
from intrusion_system.detection.tracker import TrackState, TrackedTarget


def test_temporal_confirmation_state_lifecycle():
    tc = TemporalConfirmationManager(
        min_consecutive_detections=3,
        min_duration_seconds=0.4,
        max_coast_seconds=1.0,
        require_motion_overlap=False,
    )

    t0 = 100.0
    # Frame 1: Candidate appears
    trks_f1 = [
        TrackedTarget(
            track_id=1,
            bbox=(50.0, 50.0, 100.0, 150.0),
            confidence=0.85,
            state=TrackState.TENTATIVE,
            hits=1,
            time_since_update=0,
            first_seen_time=t0,
            last_seen_time=t0,
        )
    ]
    cands1 = tc.update(trks_f1, timestamp=t0)
    assert len(cands1) == 1
    assert cands1[0].state == ConfirmationState.PERSON_CANDIDATE

    # Frame 2: Hit 2 at t=0.2s (hits=2, duration=0.2s -> still candidate)
    t1 = 100.2
    trks_f2 = [
        TrackedTarget(
            track_id=1,
            bbox=(52.0, 50.0, 102.0, 150.0),
            confidence=0.88,
            state=TrackState.TENTATIVE,
            hits=2,
            time_since_update=0,
            first_seen_time=t0,
            last_seen_time=t1,
        )
    ]
    cands2 = tc.update(trks_f2, timestamp=t1)
    assert cands2[0].state == ConfirmationState.PERSON_CANDIDATE

    # Frame 3: Hit 3 at t=0.5s (hits=3, duration=0.5s -> CONFIRMED!)
    t2 = 100.5
    trks_f3 = [
        TrackedTarget(
            track_id=1,
            bbox=(55.0, 50.0, 105.0, 150.0),
            confidence=0.90,
            state=TrackState.CONFIRMED,
            hits=3,
            time_since_update=0,
            first_seen_time=t0,
            last_seen_time=t2,
        )
    ]
    cands3 = tc.update(trks_f3, timestamp=t2)
    assert cands3[0].state == ConfirmationState.PERSON_CONFIRMED

    # Mark evidence captured
    tc.mark_evidence_captured(1, "EVT_TEST_1")
    assert cands3[0].state == ConfirmationState.EVIDENCE_CAPTURED

    # Target ceases to be detected (coast > 1.0s)
    t3 = 102.0
    cands4 = tc.update([], timestamp=t3)
    assert cands4[0].state == ConfirmationState.EVENT_CLOSED


def test_transient_single_frame_rejection():
    tc = TemporalConfirmationManager(
        min_consecutive_detections=3,
        min_duration_seconds=0.4,
        max_coast_seconds=0.5,
    )
    t0 = 100.0
    # Single frame blip
    trks = [
        TrackedTarget(
            track_id=99,
            bbox=(10.0, 10.0, 20.0, 20.0),
            confidence=0.5,
            state=TrackState.TENTATIVE,
            first_seen_time=t0,
            last_seen_time=t0,
        )
    ]
    tc.update(trks, timestamp=t0)
    # Immediately disappears
    cands = tc.update([], timestamp=t0 + 0.6)
    assert len(cands) == 1
    assert cands[0].state == ConfirmationState.REJECTED_TRANSIENT
