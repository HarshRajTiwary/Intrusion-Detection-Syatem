"""Tests for truthful system info introspection, /api/status endpoint, and dashboard rendering."""
from __future__ import annotations

from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace

import pytest

from intrusion_system.events.evidence_writer import write_dashboard_files
from intrusion_system.monitoring.metrics import MetricsTracker
from intrusion_system.monitoring.system_info import (
    build_info_from_app,
    describe_camera,
    describe_tracker,
    parse_model_metadata,
)
import scripts.serve_dashboard as sd


def test_parse_model_metadata_truthful_versions():
    m11 = parse_model_metadata("yolo11n_416_fp16.engine", "tensorrt_fp16")
    assert m11["model_name"] == "YOLO11n"
    assert m11["model_family"] == "YOLO11"
    assert m11["precision"] == "FP16"
    assert m11["backend_label"] == "TensorRT FP16"

    m8 = parse_model_metadata("yolov8n.pt", "ultralytics_yolo")
    assert m8["model_name"] == "YOLOv8n"
    assert m8["model_family"] == "YOLOv8"
    assert m8["precision"] == "FP32"
    assert m8["backend_label"] == "Ultralytics YOLO (PyTorch)"

    m8_trt = parse_model_metadata("yolov8n_fp16.engine", "tensorrt_fp16")
    assert m8_trt["model_name"] == "YOLOv8n"
    assert m8_trt["precision"] == "FP16"

    m_hog = parse_model_metadata("builtin_hog", "opencv_hog")
    assert m_hog["model_name"] == "OpenCV HOG+SVM"

    m_mock = parse_model_metadata("mock", "mock")
    assert m_mock["model_name"] == "Mock Detector"


def test_describe_camera_and_tracker_capabilities():
    pi_cam = describe_camera({"type": "csi", "model": "imx708", "width": 1280, "height": 720, "fps": 30})
    assert "IMX708" in pi_cam["label"]
    assert pi_cam["resolution"] == "1280x720"
    assert pi_cam["target_fps"] == 30
    assert pi_cam["gimbal_supported"] is False

    siyi_cam = describe_camera({"type": "siyi", "model": "siyi_a8_mini", "width": 1280, "height": 720, "fps": 25})
    assert "SIYI A8 mini" in siyi_cam["label"]
    assert siyi_cam["gimbal_supported"] is True

    trk = describe_tracker({"tracker_type": "iou_centroid", "match_thresh": 0.7, "track_buffer": 30})
    assert trk["type"] == "iou_centroid"
    assert "IoU" in trk["label"]
    assert "DeepSORT" not in trk["label"]


def _make_fake_app(model_path: str, backend: str, cam_type: str, cam_model: str):
    metrics = MetricsTracker()
    metrics.record_frame_acquired()
    metrics.record_frame_processed(18.5, 24.0, inference_ran=True)
    meta = parse_model_metadata(model_path, backend)

    fake_detector = SimpleNamespace(
        get_info=lambda: {
            "backend": backend,
            "backend_label": meta["backend_label"],
            "model_name": meta["model_name"],
            "model_family": meta["model_family"],
            "precision": meta["precision"],
            "model_path": model_path,
            "device": "NVIDIA Tegra X1 (GPU)",
            "imgsz": 416 if "416" in model_path else 320,
            "confidence": 0.35,
            "target_classes": ["person"],
        }
    )
    fake_source = SimpleNamespace(get_stats=lambda: {"connected": True, "frame_id": 42, "dropped_frames": 0, "reconnect_count": 0})
    fake_health = SimpleNamespace(
        get_health_report=lambda: SimpleNamespace(
            state=SimpleNamespace(value="HEALTHY"),
            scene_quality="NORMAL",
            storage_free_mb=12345.0,
            storage_used_pct=40.0,
            warnings=[],
            errors=[],
        )
    )
    return SimpleNamespace(
        _running=True,
        config_path="config/config_tensorrt.yaml",
        _metrics_export_path="data/diagnostics/metrics_trt.json",
        config={
            "system": {"device_id": "test_jetson_node"},
            "camera": {"type": cam_type, "model": cam_model, "width": 1280, "height": 720, "fps": 30},
            "detection": {"detector_backend": backend, "model_path": model_path, "imgsz": 416, "confidence_threshold": 0.35, "target_classes": ["person"], "enable_motion_gating": True},
            "tracking": {"tracker_type": "iou_centroid", "match_thresh": 0.7, "track_buffer": 30},
            "events": {"cloud_sync_enabled": False},
            "lora": {"enabled": False},
            "zones": {"enabled": True, "mode": "general", "list": []},
        },
        person_detector=fake_detector,
        video_source=fake_source,
        metrics=metrics,
        health_monitor=fake_health,
        siyi_adapter=None,
        lora_transmitter=None,
        cloud_uploader=None,
        camera_controller=None,
    )


def test_status_api_and_dashboard_reflect_true_running_model(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    app = _make_fake_app("yolo11n_416_fp16.engine", "tensorrt_fp16", "csi", "imx708")

    old_app = sd._app_instance
    old_startup = sd._startup_config
    old_ctrl = sd._camera_controller
    try:
        sd.set_system_context(app=app, camera_controller=None)
        info = sd.get_system_status()
        write_dashboard_files(gallery, system_info=info, sync_index=True)

        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(sd.CustomHandler, directory=str(gallery)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            conn.request("GET", "/api/status")
            resp = conn.getresponse()
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            conn.close()

            assert payload["pipeline_running"] is True
            assert payload["detector"]["model_name"] == "YOLO11n"
            assert payload["detector"]["model_file"] == "yolo11n_416_fp16.engine"
            assert payload["detector"]["imgsz"] == 416
            assert payload["tracker"]["type"] == "iou_centroid"
            assert "IMX708" in payload["camera"]["label"]
            assert payload["camera"]["gimbal_supported"] is False
            assert payload["metrics"]["avg_inference_ms"] == pytest.approx(18.5)

            # Verify HEAD /api/status
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            conn.request("HEAD", "/api/status")
            head_resp = conn.getresponse()
            head_resp.read()
            assert head_resp.status == 200
            conn.close()

            # Switch app context to YOLOv8n + SIYI A8 mini and verify server dynamically reports the change
            app_v8 = _make_fake_app("yolov8n.pt", "ultralytics_yolo", "siyi", "siyi_a8_mini")
            sd.set_system_context(app=app_v8, camera_controller=None)
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            conn.request("GET", "/api/system")
            resp2 = conn.getresponse()
            assert resp2.status == 200
            payload2 = json.loads(resp2.read().decode("utf-8"))
            conn.close()
            assert payload2["detector"]["model_name"] == "YOLOv8n"
            assert payload2["detector"]["model_file"] == "yolov8n.pt"
            assert payload2["camera"]["gimbal_supported"] is True
            assert "SIYI A8 mini" in payload2["camera"]["label"]

            # Verify live_dashboard.html and index.html both reflect truth and no stale demo labels
            for fname in ("live_dashboard.html", "index.html"):
                html_text = (gallery / fname).read_text(encoding="utf-8")
                assert "YOLO11n" in html_text
                assert "yolo11n_416_fp16.engine" in html_text
                assert "IoU + Centroid Velocity" in html_text
                assert "IMX708" in html_text
                assert "DeepSORT" not in html_text
                assert "YOLOv8n" not in html_text
        finally:
            server.shutdown()
            thread.join(2)
            server.server_close()
    finally:
        sd._app_instance = old_app
        sd._startup_config = old_startup
        sd._camera_controller = old_ctrl
