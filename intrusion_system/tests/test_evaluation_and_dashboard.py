"""Integration checks for isolated replay, evaluation accounting and gallery HTTP boundaries."""
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
from unittest.mock import patch
import cv2
import numpy as np
import pytest
from scripts.evaluate_dataset import score_events, summarize_scenarios, GROUND_TRUTH, evaluate_all
from scripts.replay_video import replay_video
from scripts.serve_dashboard import CustomHandler
from intrusion_system.camera.video_source import FileVideoSource, RTSPVideoSource, USBVideoSource
from intrusion_system.detection.person_detector import MockPersonDetector, Detection


@pytest.fixture
def short_video(tmp_path):
    path = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    assert writer.isOpened()
    for index in range(8):
        writer.write(np.full((48, 64, 3), 100 + index, np.uint8))
    writer.release()
    return path


def test_file_source_uses_media_time_and_reaches_eof(short_video):
    source = FileVideoSource(str(short_video), loop=False, real_time=False, decoder_threads=2)
    assert source.start()
    try:
        packets = [source.read() for _ in range(8)]
        assert packets[-1].timestamp - packets[0].timestamp == pytest.approx(.7, abs=1e-5)
        assert source.read() is None and source.exhausted
    finally:
        source.stop()


def test_file_source_seek_preserves_original_media_offsets(short_video):
    source = FileVideoSource(str(short_video), loop=False, real_time=False, start_frame=3)
    assert source.start()
    try:
        first = source.read()
        assert first.frame_id == 4
        assert first.timestamp - source._start_timestamp == pytest.approx(.3, abs=1e-5)
    finally:
        source.stop()


def test_decode_failure_before_declared_end_is_not_successful_eof(short_video):
    source = FileVideoSource(str(short_video), loop=False, real_time=False)
    assert source.start()
    source._expected_frames += 1  # Simulate a stream ending before its declared frame count.
    try:
        for _ in range(8):
            assert source.read() is not None
        with pytest.raises(OSError, match="not fully processed"):
            source.read()
        assert not source.exhausted
    finally:
        source.stop()


def test_failed_replay_does_not_publish_partial_output(short_video, tmp_path):
    detector = MockPersonDetector()
    destination = tmp_path / "finished.mp4"
    config = Path(__file__).resolve().parents[2] / "config/config.yaml"
    with patch("intrusion_system.main.create_person_detector", return_value=detector):
        with patch.object(detector, "detect", side_effect=RuntimeError("inference interrupted")):
            with pytest.raises(RuntimeError, match="interrupted"):
                replay_video(short_video, config, True, destination, tmp_path / "runs")
    assert not destination.exists()


@pytest.mark.parametrize("hud", [False, True])
def test_replay_runs_live_pipeline_with_isolated_outputs(short_video, tmp_path, hud):
    detector = MockPersonDetector()
    detector.set_next_detections([Detection((5, 5, 20, 30), .9)])
    config = Path(__file__).resolve().parents[2] / "config/config.yaml"
    overrides = {
        "temporal_confirmation": {"min_consecutive_detections": 2, "min_duration_seconds": .1,
                                  "require_motion_overlap": False, "require_movement": False},
        "zones": {"enabled": False}, "events": {"record_video_clips": False, "min_free_space_mb": 0},
    }
    with patch("intrusion_system.main.create_person_detector", return_value=detector):
        result = replay_video(short_video, config, save_annotated=True,
                              output_root=tmp_path / "runs", config_overrides=overrides, annotate_hud=hud)
    assert result["total_frames"] == 8 and result["confirmed_events"] == 1
    assert result["evaluated_media_seconds"] == .8
    assert result["predictions"][0]["time_seconds"] in (.1, .2)  # floating media timestamps at exact boundary
    run_dir = Path(result["output_directory"])
    assert run_dir.is_relative_to(tmp_path / "runs")
    assert (run_dir / "events.db").exists() and (run_dir / "metrics.json").exists()
    annotated = cv2.VideoCapture(str(run_dir / "annotated.mp4"))
    try:
        assert annotated.get(cv2.CAP_PROP_FPS) == pytest.approx(10)
        assert annotated.get(cv2.CAP_PROP_FRAME_COUNT) == 8
    finally:
        annotated.release()
    (run_dir / "events.db").unlink()
    (run_dir / "replay.log").unlink()  # Verify handles released after replay.


def test_positive_night_requires_detection_and_false_alarm_rate_uses_duration():
    assert GROUND_TRUTH["night_scene.mp4"]["expected_min_events"] >= 1
    rows = [
        {"truth": GROUND_TRUTH["night_scene.mp4"], "result": {"confirmed_events": 0, "evaluated_media_seconds": 50}},
        {"truth": {"is_positive": False}, "result": {"confirmed_events": 3, "evaluated_media_seconds": 1800}},
    ]
    value = summarize_scenarios(rows)
    assert value["scenario_fn"] == 1 and value["scenario_tp"] == 0
    assert value["scenario_fp"] == 1 and value["false_alarm_events"] == 3
    assert value["false_alarms_per_negative_hour"] == 6


def test_event_matching_reassigns_overlapping_intervals_and_counts_duplicates():
    predictions = [{"time_seconds": 2}, {"time_seconds": 1}, {"time_seconds": 10}]
    annotations = [{"start_seconds": 1, "end_seconds": 2}, {"start_seconds": 2, "end_seconds": 3}]
    score = score_events(predictions, annotations)
    assert (score["tp"], score["fp"], score["fn"]) == (2, 1, 0)
    assert score_events([{"time_seconds": 1}, {"time_seconds": 1}], annotations)["fp"] == 1
    assert score_events([], [annotations[0]])["recall"] == 0
    assert score_events([], [])["precision"] is None


def test_missing_dataset_does_not_report_perfect_accuracy(tmp_path):
    result = evaluate_all(tmp_path / "missing", output_root=tmp_path / "output")
    assert result["evaluated_scenarios"] == 0 and len(result["missing_scenarios"]) == 7
    assert not result["coverage_complete"] and result["event_metrics"] is None
    assert result["summary"]["scenario_accuracy"] is None


@pytest.fixture
def gallery_server(tmp_path):
    root = tmp_path / "gallery"
    root.mkdir()
    (root / "live_dashboard.html").write_text("gallery")
    (root / "clip.mp4").write_bytes(b"0123456789")
    (root / "private.db").write_text("secret")
    (root / ".hidden.html").write_text("hidden")
    (root / "empty").mkdir()
    (tmp_path / "outside.html").write_text("outside")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(CustomHandler, directory=str(root)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_port
    server.shutdown()
    thread.join(2)
    server.server_close()


def request(port, path, headers=None, method="GET"):
    client = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        client.request(method, path, headers=headers or {})
        response = client.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        client.close()


@pytest.mark.parametrize("path", ["/../outside.html", "/%2e%2e/outside.html", "/private.db", "/.hidden.html", "/empty/", "/C:%5cWindows%5cwin.ini"])
def test_gallery_denies_non_gallery_files_and_listings(gallery_server, path):
    assert request(gallery_server, path)[0] in (403, 404)


def test_gallery_byte_ranges_and_headers(gallery_server):
    status, headers, body = request(gallery_server, "/clip.mp4", {"Range": "bytes=2-5"})
    assert status == 206 and body == b"2345"
    assert headers["Content-Range"] == "bytes 2-5/10"
    assert "Access-Control-Allow-Origin" not in headers
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert request(gallery_server, "/clip.mp4", {"Range": "bytes=-3"})[2] == b"789"
    assert request(gallery_server, "/clip.mp4", {"Range": "bytes=20-"})[0] == 416
    assert request(gallery_server, "/", method="HEAD")[2] == b""
    assert request(gallery_server, "/")[2] == b"gallery"


def test_blocked_camera_worker_cannot_start_a_second_worker():
    for source in (RTSPVideoSource("test"), USBVideoSource()):
        from unittest.mock import MagicMock
        source._thread = MagicMock()
        source._thread.is_alive.return_value = True
        with patch("cv2.VideoCapture") as capture:
            assert not source.start()
            capture.assert_not_called()


def test_invalid_usb_source_never_falls_back_to_camera_zero():
    from intrusion_system.camera.video_source import create_video_source
    with pytest.raises(ValueError, match="device index"):
        create_video_source({"camera": {"type": "usb", "source": "invalid-device"}})


def test_gallery_live_preview_endpoints(gallery_server):
    import time
    from scripts.serve_dashboard import update_live_preview_frame, _frame_lock
    import scripts.serve_dashboard as sd

    # Fake a client request timestamp so on-demand compression triggers
    sd._last_client_request_time = time.time()

    # Provide a sample BGR frame
    dummy = np.full((360, 640, 3), 120, dtype=np.uint8)
    update_live_preview_frame(dummy, target_fps=20, max_w=320, quality=50)

    # Test single snapshot endpoint
    status, headers, body = request(gallery_server, "/live_preview.jpg")
    assert status == 200
    assert headers["Content-Type"] == "image/jpeg"
    assert len(body) > 100
    assert "no-store" in headers["Cache-Control"]


def test_gallery_gimbal_api_controls(gallery_server):
    import json
    from intrusion_system.camera.camera_controller import CameraController
    from scripts.serve_dashboard import set_camera_controller

    controller = CameraController(siyi_adapter=None, overview_yaw_deg=0.0, overview_pitch_deg=-15.0)
    set_camera_controller(controller)

    # Test Pan Left
    status, headers, body = request(gallery_server, "/api/gimbal?action=left")
    assert status == 200
    res = json.loads(body.decode("utf-8"))
    assert res["status"] == "ok"
    assert res["action"] == "left"
    assert res["yaw"] == -5.0

    # Test Tilt Up
    status, headers, body = request(gallery_server, "/api/gimbal?action=up")
    assert status == 200
    res = json.loads(body.decode("utf-8"))
    assert res["pitch"] == -10.0

    # Test Recenter
    status, headers, body = request(gallery_server, "/api/gimbal?action=center")
    assert status == 200
    res = json.loads(body.decode("utf-8"))
    assert res["yaw"] == 0.0
    assert res["pitch"] == -15.0

    # Test POST action
    status, headers, body = request(gallery_server, "/api/gimbal", method="POST")
    assert status == 200


