"""Tests for Pi Camera / VideoSource digital ROI zoom, pan/tilt, API, and HUD integration."""
from __future__ import annotations

from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from intrusion_system.camera.camera_controller import CameraController
from intrusion_system.camera.video_source import CSIArgusVideoSource, SyntheticVideoSource
from intrusion_system.interface.hud_renderer import HudRenderer
from intrusion_system.monitoring.system_info import build_info_from_app, describe_camera
import scripts.serve_dashboard as sd


def _quadrant_pattern_frame(width: int = 160, height: int = 120) -> np.ndarray:
    """Creates a synthetic frame with distinct solid colors in each quadrant + bright center."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    hh, hw = height // 2, width // 2
    img[:hh, :hw] = (0, 0, 255)      # Top-left: Red (BGR)
    img[:hh, hw:] = (0, 255, 0)      # Top-right: Green
    img[hh:, :hw] = (255, 0, 0)      # Bottom-left: Blue
    img[hh:, hw:] = (0, 255, 255)    # Bottom-right: Yellow
    # Center white box so centered 2x zoom primarily captures white
    ch1, ch2 = height // 4, (3 * height) // 4
    cw1, cw2 = width // 4, (3 * width) // 4
    img[ch1:ch2, cw1:cw2] = (255, 255, 255)
    return img


def test_csi_video_source_digital_zoom_and_roi_pan():
    width, height = 160, 120
    pattern = _quadrant_pattern_frame(width, height).tobytes()

    mock_proc = MagicMock()
    mock_proc.poll.return_value = None
    mock_proc.stdout.read.return_value = pattern

    with patch("subprocess.Popen", return_value=mock_proc):
        src = CSIArgusVideoSource(sensor_id=0, width=width, height=height, target_fps=30)
        assert src.start() is True
        try:
            # 1.0x returns full scene untouched
            pkt_1x = src.read(timeout=1.0)
            assert pkt_1x is not None
            assert pkt_1x.image.shape == (height, width, 3)
            assert np.array_equal(pkt_1x.image[0, 0], np.array([0, 0, 255], dtype=np.uint8))

            # 2.0x centered should zoom onto the white center patch
            lvl = src.zoom_in(step=1.0)
            assert lvl == pytest.approx(2.0)
            pkt_2x = src.read(timeout=1.0)
            assert pkt_2x is not None
            assert pkt_2x.width == width and pkt_2x.height == height
            assert pkt_2x.image.shape == (height, width, 3)
            center_pixel = pkt_2x.image[height // 2, width // 2]
            assert np.all(center_pixel > 240)

            # Pan all the way top-left at 4.0x should inspect the red quadrant
            assert src.set_digital_zoom(4.0, pan_x=-1.0, pan_y=-1.0) == pytest.approx(4.0)
            pkt_tl = src.read(timeout=1.0)
            assert pkt_tl is not None
            px_tl = pkt_tl.image[height // 2, width // 2]
            assert px_tl[2] > 230 and px_tl[0] < 20 and px_tl[1] < 20

            # Reset returns to 1.0x wide overview and centers pan
            assert src.reset_digital_zoom() == pytest.approx(1.0)
            st = src.get_digital_zoom_status()
            assert st["zoom_level"] == pytest.approx(1.0)
            assert st["pan_x"] == pytest.approx(0.0)
            assert st["pan_y"] == pytest.approx(0.0)
            stats = src.get_stats()
            assert stats["digital_zoom"] == pytest.approx(1.0)
        finally:
            src.stop()


def test_camera_controller_digital_zoom_delegation():
    src = SyntheticVideoSource(width=320, height=240, fps=60)
    ctrl = CameraController(siyi_adapter=None, digital_source=src)

    assert ctrl.get_zoom_level() == pytest.approx(1.0)
    assert ctrl.manual_zoom_in(step=0.2) == pytest.approx(1.2)
    assert ctrl.manual_zoom_in(step=0.8) == pytest.approx(2.0)

    # Pan left/up updates normalized ROI coordinates while keeping yaw/pitch API compatible
    yaw, pitch = ctrl.manual_nudge(delta_yaw=-5.0, delta_pitch=5.0)
    assert yaw == pytest.approx(-5.0)
    assert pitch == pytest.approx(-10.0)
    z_status = ctrl.get_zoom_status()
    assert z_status["mode"] == "digital_roi"
    assert z_status["zoom_level"] == pytest.approx(2.0)
    assert z_status["pan_x"] < 0.0
    assert z_status["pan_y"] < 0.0
    assert z_status["autofocus_supported"] is False

    # Center resets digital pan to (0, 0) without wiping zoom level
    ctrl.center_gimbal()
    z_centered = ctrl.get_zoom_status()
    assert z_centered["pan_x"] == pytest.approx(0.0)
    assert z_centered["pan_y"] == pytest.approx(0.0)
    assert z_centered["zoom_level"] == pytest.approx(2.0)

    # Zoom out down to clamp at 1.0x
    assert ctrl.manual_zoom_out(step=0.5) == pytest.approx(1.5)
    assert ctrl.reset_zoom() == pytest.approx(1.0)


def test_picam_zoom_dashboard_api_and_system_info(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    (gallery / "index.html").write_text("ok", encoding="utf-8")

    src = SyntheticVideoSource(width=320, height=240, fps=30)
    ctrl = CameraController(siyi_adapter=None, digital_source=src)
    hud_notices: list[str] = []

    app = SimpleNamespace(
        _running=True,
        config_path="config/config_tensorrt.yaml",
        _metrics_export_path="",
        config={
            "system": {"device_id": "jetson_nano"},
            "camera": {"type": "csi", "model": "imx708", "width": 1280, "height": 720, "fps": 30},
            "detection": {"detector_backend": "tensorrt_fp16", "model_path": "yolo11n_416_fp16.engine", "imgsz": 416},
            "tracking": {"tracker_type": "iou_centroid"},
            "events": {"cloud_sync_enabled": False},
            "lora": {"enabled": False},
            "zones": {"enabled": True, "list": []},
        },
        person_detector=None,
        video_source=src,
        metrics=None,
        health_monitor=None,
        siyi_adapter=None,
        lora_transmitter=None,
        cloud_uploader=None,
        camera_controller=ctrl,
    )

    cam_desc = describe_camera(app.config["camera"])
    assert cam_desc["gimbal_supported"] is False
    assert cam_desc["zoom_supported"] is True
    assert cam_desc["zoom_mode"] == "digital_roi"
    assert cam_desc["autofocus_supported"] is False

    old_app = sd._app_instance
    old_startup = sd._startup_config
    old_ctrl = sd._camera_controller
    old_hud = sd._hud_notifier
    try:
        sd.set_system_context(app=app, camera_controller=ctrl, hud_notifier=hud_notices.append)
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(sd.CustomHandler, directory=str(gallery)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            def _req(path: str, method: str = "POST"):
                conn = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                conn.request(method, path)
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                conn.close()
                return resp.status, body

            # Zoom in via HTTP API
            st, body = _req("/api/gimbal?action=zoom_in")
            assert st == 200
            assert body["zoom"] == pytest.approx(1.2)
            assert body["zoom_mode"] == "digital_roi"
            assert "DIGITAL ZOOM" in body["msg"]

            # Direct zoom level via set_zoom
            st, body = _req("/api/gimbal?action=set_zoom&zoom=2.5")
            assert st == 200
            assert body["zoom"] == pytest.approx(2.5)

            # Pan while zoomed
            st, body = _req("/api/gimbal?action=left")
            assert st == 200
            assert body["pan_x"] < 0.0
            assert "ROI LEFT" in body["msg"]

            # Autofocus reports honest hardware limitation
            st, body = _req("/api/gimbal?action=autofocus")
            assert st == 200
            assert "N/A" in body["msg"]

            # /api/status reflects updated zoom level
            st, status_payload = _req("/api/status", method="GET")
            assert st == 200
            assert status_payload["camera"]["zoom_supported"] is True
            assert status_payload["camera"]["zoom_level"] == pytest.approx(2.5)
            assert status_payload["camera"]["zoom_mode"] == "digital_roi"
            assert status_payload["camera"]["gimbal_supported"] is False

            # Reset zoom back to 1.0x
            st, body = _req("/api/gimbal?action=zoom_reset")
            assert st == 200
            assert body["zoom"] == pytest.approx(1.0)
            assert build_info_from_app(app)["camera"]["zoom_level"] == pytest.approx(1.0)
            assert any("DIGITAL ZOOM" in n for n in hud_notices)
        finally:
            server.shutdown()
            thread.join(2)
            server.server_close()
    finally:
        sd._app_instance = old_app
        sd._startup_config = old_startup
        sd._camera_controller = old_ctrl
        sd._hud_notifier = old_hud


def test_hud_renderer_displays_zoom_without_error():
    hud = HudRenderer()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    out = hud.render(frame=frame, tracks=[], detections=[], zones=[], zoom_level=2.4)
    assert out.shape == (360, 640, 3)
