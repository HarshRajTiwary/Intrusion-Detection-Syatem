"""Unit tests for polygonal intrusion zones and dwell-time evaluation."""

import pytest

from intrusion_system.detection.temporal_confirmation import (
    CandidateRecord,
    ConfirmationState,
)
from intrusion_system.detection.zone_manager import (
    ZoneDefinition,
    ZoneManager,
    is_point_in_polygon,
)


def test_point_in_polygon_geometry():
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert is_point_in_polygon((5.0, 5.0), poly) is True
    assert is_point_in_polygon((15.0, 5.0), poly) is False
    assert is_point_in_polygon((5.0, -1.0), poly) is False


def test_zone_manager_dwell_and_alert():
    # Restricted perimeter in bottom half of image [y: 0.5 to 1.0]
    zone = ZoneDefinition(
        name="back_fence",
        polygon=[(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)],
        restricted=True,
        min_dwell_time_seconds=0.3,
    )
    zm = ZoneManager(mode="perimeter_only", zones=[zone])

    # Candidate outside zone (y2 = 200 on 600h -> 0.33)
    cand = CandidateRecord(
        track_id=5,
        state=ConfirmationState.PERSON_CONFIRMED,
        first_detected_time=100.0,
        last_detected_time=100.0,
        latest_bbox=(100.0, 100.0, 200.0, 200.0),
    )
    evts1 = zm.evaluate_target(cand, frame_width=640, frame_height=600, timestamp=100.0)
    assert len(evts1) == 0

    # Candidate moves into zone (y2 = 450 on 600h -> 0.75) at t=100.1s
    cand.latest_bbox = (100.0, 300.0, 200.0, 450.0)
    evts2 = zm.evaluate_target(cand, frame_width=640, frame_height=600, timestamp=100.1)
    # Dwell = 0.0s < min_dwell (0.3s)
    assert len(evts2) == 0

    # At t=100.5s: dwell = 0.4s >= min_dwell (0.3s) -> Intrusion triggered!
    evts3 = zm.evaluate_target(cand, frame_width=640, frame_height=600, timestamp=100.5)
    assert len(evts3) == 1
    assert evts3[0].is_intrusion is True
    assert evts3[0].zone_name == "back_fence"

    # Next frame at t=100.6s: should NOT duplicate alert for same track
    evts4 = zm.evaluate_target(cand, frame_width=640, frame_height=600, timestamp=100.6)
    assert len(evts4) == 0


def test_zone_manager_exclusion_mask():
    excl = ZoneDefinition(
        name="tree_canopy",
        polygon=[(0.7, 0.0), (1.0, 0.0), (1.0, 0.4), (0.7, 0.4)],
        restricted=False,
        is_exclusion_mask=True,
    )
    perm = ZoneDefinition(
        name="full_field",
        polygon=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        restricted=True,
        min_dwell_time_seconds=0.1,
    )
    zm = ZoneManager(zones=[excl, perm])

    # Target in exclusion area (x=0.85, y=0.2)
    cand = CandidateRecord(
        track_id=7,
        state=ConfirmationState.PERSON_CONFIRMED,
        first_detected_time=100.0,
        last_detected_time=100.0,
        latest_bbox=(800.0, 100.0, 900.0, 200.0),
    )
    # frame_width=1000, frame_height=1000 -> norm bx=0.85, by=0.2
    evts = zm.evaluate_target(cand, frame_width=1000, frame_height=1000, timestamp=100.5)
    assert len(evts) == 0
