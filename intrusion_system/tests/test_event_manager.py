"""Unit tests for EventManager, SQLite database, and evidence capture."""

from pathlib import Path
import tempfile
import time

import numpy as np
import pytest

from intrusion_system.detection.temporal_confirmation import (
    CandidateRecord,
    ConfirmationState,
)
from intrusion_system.detection.zone_manager import ZoneEvent
from intrusion_system.events.database import EventDatabase, EventRecord
from intrusion_system.events.event_manager import EventManager
from intrusion_system.events.evidence_writer import EvidenceWriter
from intrusion_system.events.retention import RetentionManager


@pytest.fixture
def temp_event_env():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        db_path = tmp / "events.db"
        ev_dir = tmp / "events"
        db = EventDatabase(db_path)
        ew = EvidenceWriter(base_dir=ev_dir, record_video_clips=True, detected_intruder_dir=tmp / "gallery")
        ret = RetentionManager(database=db, evidence_dir=ev_dir)
        em = EventManager(
            database=db,
            evidence_writer=ew,
            retention_manager=ret,
            camera_id="test_cam",
            camera_model="siyi_a8_mini",
            cooldown_seconds=1.0,
        )
        yield em, db, ew, ev_dir
        em.close()


def test_event_manager_lifecycle(temp_event_env):
    em, db, ew, ev_dir = temp_event_env

    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    # Feed some circular buffer frames
    for i in range(5):
        em.buffer_frame(timestamp=100.0 + i * 0.1, frame=frame)

    cand = CandidateRecord(
        track_id=101,
        state=ConfirmationState.PERSON_CONFIRMED,
        first_detected_time=100.0,
        last_detected_time=100.5,
        latest_bbox=(50.0, 50.0, 150.0, 180.0),
        max_confidence=0.88,
    )
    zone_evt = ZoneEvent(
        track_id=101,
        zone_name="perimeter_A",
        is_intrusion=True,
        dwell_time_seconds=0.5,
        point=(100.0, 180.0),
        norm_point=(0.31, 0.75),
    )

    evt_id = em.trigger_intrusion_event(
        candidate=cand,
        zone_event=zone_evt,
        current_frame=frame,
        motion_score=0.15,
    )

    assert evt_id is not None
    assert "TRK101" in evt_id

    # Verify database insertion
    rec = db.get_event(evt_id)
    assert rec is not None
    assert rec["track_id"] == 101
    assert rec["zone_name"] == "perimeter_A"
    assert rec["detection_class"] == "person"
    assert rec["confidence"] == pytest.approx(0.88)

    # Verify filesystem media
    event_folder = Path(rec["evidence_dir"])
    assert event_folder.exists()
    assert (event_folder / "overview.jpg").exists()
    assert (event_folder / "detected_person.jpg").exists()
    assert (event_folder / "metadata.json").exists()
    assert (event_folder / "before_event.mp4").exists()

    # Duplicate within cooldown should return None
    dup = em.trigger_intrusion_event(
        candidate=cand,
        zone_event=zone_evt,
        current_frame=frame,
    )
    assert dup is None
