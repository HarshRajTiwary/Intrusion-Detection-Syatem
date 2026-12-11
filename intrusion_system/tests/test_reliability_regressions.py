"""Regression contracts for storage, timing, association, and failure recovery."""
from dataclasses import replace
from pathlib import Path
import json
import sqlite3
import threading
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from intrusion_system.detection.person_detector import Detection, create_person_detector
from intrusion_system.detection.tracker import PersonTracker, TrackedTarget
from intrusion_system.detection.temporal_confirmation import CandidateRecord, ConfirmationState, TemporalConfirmationManager
from intrusion_system.detection.motion_detector import MotionResult, MotionROI
from intrusion_system.detection.zone_manager import ZoneManager, ZoneDefinition
from intrusion_system.events.database import EventDatabase, EventRecord
from intrusion_system.events.event_manager import EventManager
from intrusion_system.events.evidence_writer import EvidenceWriter, CircularFrameBuffer
from intrusion_system.events.retention import RetentionManager
from intrusion_system.events.storage import event_path
from intrusion_system.monitoring.watchdog import Watchdog
from intrusion_system.monitoring.metrics import MetricsTracker
from intrusion_system.utils.validation import validate_config, ConfigValidationError


def record(root, event_id="EVT_1", timestamp="2000-01-01T00:00:00+00:00"):
    return EventRecord(event_id, timestamp, timestamp, "test", "generic", "person", .9, 1,
                       .1, 1, "zone", 1, 0, 0, 100, 50, 50, str(root / timestamp[:10] / event_id))


def candidate(track_id=1):
    return CandidateRecord(track_id, ConfirmationState.PERSON_CONFIRMED, 0, 1,
                           latest_bbox=(5, 5, 20, 25), max_confidence=.9)


@pytest.fixture
def env(tmp_path):
    db = EventDatabase(tmp_path / "events.db")
    writer = EvidenceWriter(tmp_path / "events", record_video_clips=False,
                            detected_intruder_dir=tmp_path / "gallery")
    ret = RetentionManager(db, writer.base_dir, min_free_space_mb=0, max_storage_usage_percent=100)
    manager = EventManager(db, writer, ret, cooldown_seconds=3, post_event_seconds=0)
    yield manager, db, writer, ret
    manager.close()


def test_database_connection_closes_on_success_and_rollback(tmp_path):
    db = EventDatabase(tmp_path / "db.sqlite")
    with db._get_connection() as connection:
        connection.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")
    with pytest.raises(RuntimeError):
        with db._get_connection() as failed:
            failed.execute("DELETE FROM events")
            raise RuntimeError("abort")
    with pytest.raises(sqlite3.ProgrammingError):
        failed.execute("SELECT 1")
    db.db_path.unlink()  # Also detects leaked Windows handles.


def test_failed_images_do_not_acknowledge_or_start_cooldown(env):
    manager, db, writer, _ = env
    frame = np.zeros((32, 32, 3), np.uint8)
    with patch.object(writer, "_atomic_save_image", return_value=False):
        assert manager.trigger_intrusion_event(candidate(), None, frame) is None
    failed = db.query_recent_events()[0]
    assert failed["status"] == "EVIDENCE_FAILED"
    assert not failed["has_overview"] and not failed["has_crop"]
    assert manager._last_event_times == {}
    assert not (writer.detected_intruder_dir / "intruder_log.csv").exists()
    assert manager.trigger_intrusion_event(candidate(), None, frame)


def test_database_failure_remains_retryable_without_gallery_entry(env):
    manager, db, writer, _ = env
    frame = np.zeros((32, 32, 3), np.uint8)
    with patch.object(db, "insert_event", return_value=False):
        assert manager.trigger_intrusion_event(candidate(), None, frame) is None
    metadata = next(writer.base_dir.rglob("metadata.json"))
    assert json.loads(metadata.read_text())["status"] == "DATABASE_FAILED"
    assert not (writer.detected_intruder_dir / "intruder_log.csv").exists()
    assert manager.trigger_intrusion_event(candidate(), None, frame)


def test_event_identifiers_unique_with_same_track_and_second(env):
    manager, db, _, _ = env
    manager.cooldown_seconds = 0
    frame = np.zeros((32, 32, 3), np.uint8)
    first = manager.trigger_intrusion_event(candidate(), None, frame)
    second = manager.trigger_intrusion_event(candidate(), None, frame)
    assert first != second and db.count_events() == 2


def test_event_directory_collision_cannot_overwrite_evidence(env):
    _, _, writer, _ = env
    path = writer.create_event_directory("2026-11-02", "EVT_existing")
    marker = path / "overview.jpg"
    marker.write_bytes(b"original evidence")
    with pytest.raises(FileExistsError):
        writer.create_event_directory("2026-11-02", "EVT_existing")
    assert marker.read_bytes() == b"original evidence"


@pytest.mark.parametrize("finish", ["failed_encoder", "shutdown", "memory_limit"])
def test_post_recording_failure_has_truthful_status(env, finish):
    manager, db, writer, _ = env
    writer.record_video_clips = True
    manager.post_event_seconds = 1
    frame = np.zeros((32, 32, 3), np.uint8)
    event = manager.trigger_intrusion_event(candidate(), None, frame)
    assert db.get_event(event)["status"] == "RECORDING"
    with patch.object(writer, "_write_video_clip", return_value=finish != "failed_encoder"):
        if finish == "shutdown":
            manager.close()
        else:
            if finish == "memory_limit":
                manager.max_post_bytes = frame.nbytes
            manager.buffer_frame(2, frame)
    row = db.get_event(event)
    assert row["status"] == "PARTIAL_EVIDENCE"
    assert bool(row["has_video"]) == (finish != "failed_encoder")
    assert not manager._active_post_recordings
    metadata = json.loads((Path(row["evidence_dir"]) / "metadata.json").read_text())
    assert metadata["status"] == row["status"]


def test_post_recording_success_updates_database_and_metadata(env):
    manager, db, writer, _ = env
    writer.record_video_clips = True
    manager.post_event_seconds = .2
    frame = np.full((32, 32, 3), 120, np.uint8)
    event = manager.trigger_intrusion_event(candidate(), None, frame)
    manager.buffer_frame(1.1, frame)
    manager.buffer_frame(1.21, frame)
    row = db.get_event(event)
    assert row["status"] == "EVIDENCE_CAPTURED" and row["has_video"]
    assert (Path(row["evidence_dir"]) / "after_event.mp4").stat().st_size > 0


def test_recording_concurrency_limit_preserves_primary_images(env):
    manager, db, writer, _ = env
    writer.record_video_clips = True
    manager.post_event_seconds = 2
    manager.max_active_recordings = 1
    frame = np.zeros((32, 32, 3), np.uint8)
    manager.trigger_intrusion_event(candidate(1), None, frame)
    second = manager.trigger_intrusion_event(candidate(2), None, frame)
    assert len(manager._active_post_recordings) == 1
    assert db.get_event(second)["status"] == "PARTIAL_EVIDENCE"
    assert db.get_event(second)["has_overview"]


def test_prebuffer_bounds_and_timestamp_reset():
    frame = np.zeros((10, 10, 3), np.uint8)
    buffer = CircularFrameBuffer(10, 25, max_bytes=2 * frame.nbytes)
    for stamp in (0, 1, 2, 3):
        buffer.append(stamp, frame)
    assert [stamp for stamp, _ in buffer.get_frames()] == [2, 3]
    buffer.append(30, frame)
    assert len(buffer.get_frames()) == 1
    buffer.append(1, frame)
    assert [stamp for stamp, _ in buffer.get_frames()] == [1]
    frame[:] = 255
    assert not buffer.get_frames()[0][1].any()
    buffer.append(30, np.zeros((100, 100, 3), np.uint8))
    assert not buffer.get_frames()  # Oversized frames must still age out stale history.


def test_retention_pages_past_500_in_true_oldest_order(env):
    _, db, writer, ret = env
    for index in range(505):
        assert db.insert_event(record(writer.base_dir, f"EVT_{index:04}"))
    eligible = list(ret._candidates())
    assert len(eligible) == 505
    assert [r["event_id"] for r in eligible] == [f"EVT_{i:04}" for i in range(505)]
    assert ret.prune_expired_events() == 505
    assert db.count_events() == 0


def test_retention_keeps_record_when_delete_fails(env):
    _, db, writer, ret = env
    item = record(writer.base_dir)
    Path(item.evidence_dir).mkdir(parents=True)
    db.insert_event(item)
    with patch("intrusion_system.events.retention.shutil.rmtree", side_effect=PermissionError("locked")):
        assert ret.prune_expired_events() == 0
    assert db.get_event(item.event_id) is not None


def test_retention_rejects_external_directory(env, tmp_path):
    _, db, writer, ret = env
    external = tmp_path / "unrelated"
    external.mkdir()
    marker = external / "keep.txt"
    marker.write_text("keep")
    item = replace(record(writer.base_dir), evidence_dir=str(external))
    db.insert_event(item)
    assert ret.prune_expired_events() == 0
    assert marker.read_text() == "keep"
    assert db.get_event(item.event_id)


def test_retention_excludes_active_and_already_pruned(env):
    _, db, writer, ret = env
    db.insert_event(replace(record(writer.base_dir, "ACTIVE"), status="RECORDING"))
    db.insert_event(replace(record(writer.base_dir, "PRUNED"), status="PRUNED_EMERGENCY"))
    assert list(ret._candidates()) == []


def test_storage_warning_honors_configured_percent(env):
    _, _, _, ret = env
    ret.max_storage_usage_percent = 80
    usage = MagicMock(total=1000, used=850, free=150)
    with patch("intrusion_system.events.retention.shutil.disk_usage", return_value=usage):
        assert ret.check_storage().is_warning
        assert not ret.check_storage().is_critical


def test_retention_removes_only_linked_gallery_copies(env):
    manager, db, writer, ret = env
    frame = np.zeros((32, 32, 3), np.uint8)
    event_id = manager.trigger_intrusion_event(candidate(), None, frame)
    crop, overview = writer.save_instant_capture(frame)
    ret.gallery_cleanup = writer.prune_gallery_event
    ret.retention_days = 0
    assert ret.prune_expired_events() == 1
    assert db.get_event(event_id) is None
    assert Path(crop).exists() and Path(overview).exists()
    assert len(list(writer.detected_intruder_dir.glob("*.jpg"))) == 2
    assert event_id not in (writer.detected_intruder_dir / "intruder_log.csv").read_text()


def test_gallery_html_escapes_zone_and_filenames(env):
    manager, db, writer, _ = env
    frame = np.zeros((32, 32, 3), np.uint8)
    writer.save_instant_capture(frame, class_name="../../outside", zone='<script>alert(1)</script>')
    page = (writer.detected_intruder_dir / "live_dashboard.html").read_text(encoding="utf-8")
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert all(p.parent == writer.detected_intruder_dir for p in writer.detected_intruder_dir.glob("*.jpg"))


def test_class_aware_nms_and_motion_slice_budget(monkeypatch):
    from types import SimpleNamespace
    from contextlib import nullcontext
    import sys
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    from intrusion_system.detection.person_detector import YOLOv8PersonDetector
    import logging
    detector = YOLOv8PersonDetector.__new__(YOLOv8PersonDetector)
    detector.model = MagicMock()
    detector.target_classes = {"person", "dog"}
    detector.max_motion_slices = 2
    detector.imgsz = 320
    detector.confidence_threshold = .35
    detector.nms_iou_threshold = .45
    detector.device = "cpu"
    detector.logger = logging.getLogger("test")
    boxes = [SimpleNamespace(cls=np.array([index]), conf=np.array([confidence]),
                             xyxy=np.array([[0, 0, 20, 40]]))
             for index, confidence in ((0, .9), (0, .8), (1, .85))]
    detector.model.predict.return_value = [SimpleNamespace(boxes=boxes, names={0: "person", 1: "dog"})]
    result = detector.detect(np.zeros((200, 200, 3), np.uint8))
    assert {d.class_name for d in result.detections} == {"person", "dog"}
    assert len(result.detections) == 2
    detector.model.predict.reset_mock()
    detector.model.predict.return_value = []
    rois = [MotionROI(100, 100, 20, 20, 400, 110, 110) for _ in range(8)]
    detector.detect(np.zeros((200, 200, 3), np.uint8), rois)
    assert detector.model.predict.call_count == 3  # Full frame + at most two slices.
    assert all(call.kwargs["conf"] == .35 and call.kwargs["imgsz"] == 320
               for call in detector.model.predict.call_args_list)


def test_tracker_never_associates_different_classes():
    tracker = PersonTracker(min_hits_to_confirm=1)
    box = (0, 0, 30, 50)
    tracker.update([Detection(box, .9, class_name="person")], timestamp=0)
    tracks = tracker.update([Detection(box, .9, class_name="dog")], timestamp=1)
    assert {t.class_name: t.track_id for t in tracks} == {"person": 1, "dog": 2}
    assert len(tracker.confirmed_tracks) == 1


def test_tracker_prediction_uses_elapsed_time_and_observed_velocity():
    tracker = PersonTracker(min_hits_to_confirm=1)
    tracker.update([Detection((0, 0, 20, 40), .9)], timestamp=0)
    tracks = tracker.update([Detection((10, 0, 30, 40), .9)], timestamp=1)
    assert tracks[0].vx == pytest.approx(3)
    tracks = tracker.update([], timestamp=3)
    assert tracks[0].bbox[0] == pytest.approx(16)  # 10 + 3 pixels/s * 2s


def test_coasting_never_advances_confirmation_and_reacquisition_restarts():
    temporal = TemporalConfirmationManager(3, 0, max_coast_seconds=1, require_motion_overlap=False)
    track = TrackedTarget(1, (0, 0, 20, 40), .9)
    temporal.update([track], timestamp=0)
    track.time_since_update = 1
    stale = temporal.update([track], timestamp=.1)[0]
    assert stale.consecutive_hits == 0 and stale.last_detected_time == 0 and not stale.is_observed
    track.time_since_update = 0
    assert temporal.update([track], timestamp=.2)[0].consecutive_hits == 1
    fresh = temporal.update([track], timestamp=2)[0]
    assert fresh.consecutive_hits == 1 and fresh.first_detected_time == 2


def test_uncertain_candidate_recovers_when_spatial_motion_arrives():
    temporal = TemporalConfirmationManager(1, 0, require_motion_overlap=True)
    track = TrackedTarget(1, (0, 0, 20, 40), .9)
    assert temporal.update([track], timestamp=0)[0].state == ConfirmationState.UNCERTAIN
    outside = MotionResult(True, .1, [MotionROI(100, 100, 20, 40, 800, 110, 120)], np.zeros((150, 150), np.uint8))
    assert temporal.update([track], outside, timestamp=.1)[0].state == ConfirmationState.UNCERTAIN
    inside = MotionResult(True, .1, [MotionROI(0, 0, 20, 40, 800, 10, 20)], outside.motion_mask)
    assert temporal.update([track], inside, timestamp=.2)[0].state == ConfirmationState.PERSON_CONFIRMED


@pytest.mark.parametrize("movement,expected", [(False, True), (True, False)])
def test_stationary_policy_is_explicit(movement, expected):
    temporal = TemporalConfirmationManager(1, 0, require_motion_overlap=False, require_movement=movement)
    track = TrackedTarget(1, (0, 0, 20, 40), .9, is_stationary=True)
    value = temporal.update([track], timestamp=0)[0]
    assert (value.state == ConfirmationState.PERSON_CONFIRMED) == expected


def test_zone_dwell_resets_on_missing_observation_and_retry_is_possible():
    zone = ZoneDefinition("test", [(0, 0), (1, 0), (1, 1), (0, 1)], min_dwell_time_seconds=1)
    manager = ZoneManager(zones=[zone])
    cand = candidate()
    assert not manager.evaluate_target(cand, 100, 100, 0)
    cand.is_observed = False
    assert not manager.evaluate_target(cand, 100, 100, 1)
    cand.is_observed = True
    assert not manager.evaluate_target(cand, 100, 100, 2)
    assert manager.evaluate_target(cand, 100, 100, 3)
    assert not manager.evaluate_target(cand, 100, 100, 4)
    manager.retry_alert(cand.track_id, "test")
    assert manager.evaluate_target(cand, 100, 100, 4)
    manager.retain_tracks(set())
    assert not manager._dwell_tracker and not manager._alerted_pairs


def test_watchdog_callback_can_feed_and_stop_without_deadlock():
    done = threading.Event()
    def callback(component, elapsed):
        watchdog.feed("recovery")
        watchdog.stop()
        done.set()
    watchdog = Watchdog(.02, .01, callback)
    watchdog.feed("acquisition")
    watchdog.start()
    try:
        assert done.wait(1)
    finally:
        watchdog.stop()
    assert not watchdog._thread.is_alive()


def test_slow_inference_cannot_rewind_file_or_restart_healthy_camera():
    import time
    from intrusion_system.main import IntrusionDetectionApp
    app = IntrusionDetectionApp.__new__(IntrusionDetectionApp)
    app.config = {"camera": {"type": "file"}}
    app.logger = MagicMock()
    app._recovery_requested = threading.Event()
    app.watchdog = Watchdog(timeout_seconds=5)
    app.video_source = MagicMock()
    app._handle_watchdog_timeout("acquisition", 6)
    assert not app._recovery_requested.is_set()
    app.config["camera"]["type"] = "rtsp"
    app.video_source.is_connected.return_value = True
    app.video_source.get_stats.return_value = {"last_frame_timestamp": time.time()}
    app._handle_watchdog_timeout("acquisition", 6)
    assert not app._recovery_requested.is_set()
    app.video_source.is_connected.return_value = False
    app._handle_watchdog_timeout("acquisition", 6)
    assert app._recovery_requested.is_set()


def test_metrics_exclude_skipped_inference_and_include_source_drops():
    metrics = MetricsTracker()
    metrics.record_frame_processed(10, 12)
    metrics.record_frame_processed(0, 2, inference_ran=False)
    metrics.record_dropped_frame()
    metrics.update_source_stats({"dropped_frames": 5, "reconnect_count": 2})
    snapshot = metrics.compute_snapshot()
    assert snapshot.avg_inference_ms == 10
    assert snapshot.inference_calls == snapshot.inference_skipped_frames == 1
    assert snapshot.dropped_frames == 6 and snapshot.reconnect_count == 2


def test_explicit_backend_failure_does_not_silently_substitute():
    with patch("intrusion_system.detection.person_detector.YOLOv8PersonDetector", side_effect=ImportError("missing")):
        with pytest.raises(RuntimeError, match="YOLO initialization failed"):
            create_person_detector({"detection": {"detector_backend": "yolo"}})
        with pytest.raises(RuntimeError):
            create_person_detector({"detection": {"detector_backend": "auto"}})
    with pytest.raises(ValueError, match="Unsupported"):
        create_person_detector({"detection": {"detector_backend": "onnx"}})


@pytest.mark.parametrize("section,key,value", [
    ("camera", "queue_size", 0), ("events", "post_event_seconds", -1),
    ("events", "max_active_recordings", 1.5), ("motion", "warmup_frames", -1),
    ("detection", "max_motion_slices", 100), ("detection", "confidence_threshold", float("nan")),
    ("detection", "detector_backend", "tensorrt"), ("tracking", "tracker_type", "bytetrack"),
    ("events", "record_video_clips", "false"), ("camera", "start_frame", -1),
])
def test_invalid_configuration_rejected_before_filesystem_writes(section, key, value):
    import yaml
    config = yaml.safe_load((Path(__file__).resolve().parents[2] / "config/config.yaml").read_text())
    config[section][key] = value
    with pytest.raises(ConfigValidationError):
        validate_config(config)


def test_disabled_video_does_not_copy_pre_event_frames(env):
    manager, _, _, _ = env
    manager.buffer_frame(1, np.zeros((32, 32, 3), np.uint8))
    assert not manager.circular_buffer.get_frames()
    assert manager._last_frame_timestamp == 1
