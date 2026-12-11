"""Unit and integration tests for Raspberry Pi 5 CSI camera, GPIO LoRa, NCNN metadata, and config."""
from __future__ import annotations

from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import yaml

from intrusion_system.camera.camera_controller import CameraController
from intrusion_system.camera.video_source import PiLibcameraVideoSource, create_video_source
from intrusion_system.detection.person_detector import YOLOv8PersonDetector
from intrusion_system.monitoring.system_info import describe_camera, parse_model_metadata
from intrusion_system.utils.validation import validate_config
import lora_person_transmitter as lpt
import scripts.serve_dashboard as sd


def test_config_pi5_yaml_is_valid(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    cfg_file = repo_root / "config" / "config_pi5.yaml"
    assert cfg_file.is_file()
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    cfg["events"]["storage_root"] = str(tmp_path / "data")
    cfg["events"]["evidence_dir"] = str(tmp_path / "data/events")
    cfg["events"]["database_path"] = str(tmp_path / "data/db/events.db")
    cfg["events"]["detected_intruder_dir"] = str(tmp_path / "detected_intruder")
    validate_config(cfg)
    assert cfg["lora"]["pin_sck"] == 23
    assert cfg["lora"]["pin_mosi"] == 19
    assert cfg["lora"]["pin_miso"] == 21
    assert cfg["lora"]["pin_cs"] == 24
    assert cfg["lora"]["pin_rst"] == 22
    assert cfg["lora"]["interval_seconds"] == 2.0


def test_pi_libcamera_picamera2_backend_and_autofocus(monkeypatch):
    width, height = 160, 120
    frame_bgr = np.zeros((height, width, 3), dtype=np.uint8)
    frame_bgr[:, :] = (10, 200, 30)

    created_instances = []

    class FakePicamera2:
        @staticmethod
        def global_camera_info():
            return [{"Model": "imx708", "Id": "/base/axi/pcie@120000/rp1/i2c@88000/imx708@1a"}]

        def __init__(self, camera_num=0):
            self.camera_num = camera_num
            self.camera_controls = {
                "AfMode": (0, 2, 2),
                "LensPosition": (0.0, 10.0, 1.0),
                "Contrast": (0.0, 32.0, 1.0),
                "Brightness": (-1.0, 1.0, 0.0),
                "Saturation": (0.0, 32.0, 1.0),
                "AwbMode": (0, 7, 0),
                "FrameRate": (1.0, 120.0, 30.0),
            }
            self.controls_history = []
            self.configured = None
            self.started = False
            self.stopped = False
            self.closed = False
            self.af_cycles = 0
            created_instances.append(self)

        def create_video_configuration(self, **kwargs):
            return kwargs

        def configure(self, cfg):
            self.configured = cfg

        def set_controls(self, ctrl):
            self.controls_history.append(dict(ctrl))

        def start(self):
            self.started = True

        def capture_array(self, stream_name="main"):
            return frame_bgr

        def autofocus_cycle(self, wait=False):
            self.af_cycles += 1
            return True

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

    fake_controls = SimpleNamespace(
        AwbModeEnum=SimpleNamespace(Auto=0, Tungsten=1, Fluorescent=2, Indoor=3, Daylight=4, Cloudy=5),
        AfModeEnum=SimpleNamespace(Manual=0, Auto=1, Continuous=2),
        AfTriggerEnum=SimpleNamespace(Start=0, Cancel=1),
    )

    class FakeTransform:
        def __init__(self, hflip=0, vflip=0):
            self.hflip = hflip
            self.vflip = vflip

    monkeypatch.setitem(sys.modules, "picamera2", SimpleNamespace(Picamera2=FakePicamera2))
    monkeypatch.setitem(sys.modules, "libcamera", SimpleNamespace(Transform=FakeTransform, controls=fake_controls))

    src = PiLibcameraVideoSource(
        sensor_id=0,
        width=width,
        height=height,
        target_fps=25,
        flip_method=2,
        backend="picamera2",
    )
    assert src.start() is True
    try:
        assert src.is_connected() is True
        assert src.autofocus_supported is True
        cam = created_instances[0]
        assert cam.configured["main"]["format"] == "RGB888"  # OpenCV BGR layout in Picamera2
        assert cam.configured["transform"].hflip == 1 and cam.configured["transform"].vflip == 1

        pkt = src.read(timeout=1.0)
        assert pkt is not None
        assert pkt.image.shape == (height, width, 3)
        assert np.array_equal(pkt.image[0, 0], np.array([10, 200, 30], dtype=np.uint8))

        # Verify autofocus and manual focus delegation
        assert src.trigger_autofocus() is True
        assert cam.af_cycles == 1
        pos_near = src.focus_near()
        assert pos_near == pytest.approx(1.5)
        pos_far = src.focus_far()
        assert pos_far == pytest.approx(1.0)

        # Verify stats
        stats = src.get_stats()
        assert stats["backend"] == "picamera2"
        assert stats["autofocus_supported"] is True
    finally:
        src.stop()
        assert created_instances[0].stopped is True
        assert created_instances[0].closed is True
        assert src.is_connected() is False


def test_pi_libcamera_rpicam_yuv420_pipe_fallback(monkeypatch):
    width, height = 160, 120
    # Create BGR image and encode to YUV420 I420 bytes just like rpicam-vid --codec yuv420
    bgr_src = np.full((height, width, 3), (40, 120, 210), dtype=np.uint8)
    yuv_planar = cv2.cvtColor(bgr_src, cv2.COLOR_BGR2YUV_I420).tobytes()
    assert len(yuv_planar) == (width * height * 3) // 2

    mock_proc = MagicMock()
    mock_proc.poll.return_value = None
    mock_proc.stdout.read.return_value = yuv_planar

    # Simulate picamera2 missing, rpicam-vid present
    monkeypatch.setitem(sys.modules, "picamera2", None)
    with patch("shutil.which", side_effect=lambda name: "/usr/bin/rpicam-vid" if name == "rpicam-vid" else None):
        with patch("subprocess.Popen", return_value=mock_proc) as popen_mock:
            src = PiLibcameraVideoSource(
                sensor_id=1,
                width=width,
                height=height,
                target_fps=25,
                flip_method=2,
                backend="auto",
            )
            assert src.start() is True
            try:
                cmd_args = popen_mock.call_args[0][0]
                assert cmd_args[0] == "/usr/bin/rpicam-vid"
                assert "--camera" in cmd_args and "1" in cmd_args
                assert "--codec" in cmd_args and "yuv420" in cmd_args
                assert "--flush" in cmd_args
                assert "--hflip" in cmd_args and "--vflip" in cmd_args

                pkt = src.read(timeout=1.0)
                assert pkt is not None
                assert pkt.image.shape == (height, width, 3)
                assert np.allclose(pkt.image[0, 0], [40, 120, 210], atol=5)
                assert src.get_stats()["backend"] == "rpicam-vid"
            finally:
                src.stop()


def test_camera_controller_and_dashboard_autofocus_with_pi_cam3(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    (gallery / "index.html").write_text("ok", encoding="utf-8")

    fake_src = MagicMock()
    fake_src.autofocus_supported = True
    fake_src.trigger_autofocus.return_value = True
    fake_src.focus_near.return_value = 1.5
    fake_src.focus_far.return_value = 1.0
    fake_src.get_digital_zoom_status.return_value = {
        "zoom_level": 1.0,
        "max_zoom_level": 6.0,
        "pan_x": 0.0,
        "pan_y": 0.0,
        "is_zoomed": False,
    }

    ctrl = CameraController(siyi_adapter=None, digital_source=fake_src)
    assert ctrl.get_zoom_status()["autofocus_supported"] is True

    old_ctrl = sd._camera_controller
    try:
        sd.set_camera_controller(ctrl)
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(sd.CustomHandler, directory=str(gallery)))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
            conn.request("POST", "/api/gimbal?action=autofocus")
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            conn.close()
            assert resp.status == 200
            assert body["msg"] == "AUTOFOCUS TRIGGERED"
            fake_src.trigger_autofocus.assert_called_once()
        finally:
            server.shutdown()
            thread.join(2)
            server.server_close()
    finally:
        sd._camera_controller = old_ctrl


def test_lora_transmitter_pi5_lgpio_fallback(monkeypatch):
    fake_lgpio = MagicMock()
    fake_lgpio.gpiochip_open.return_value = 7
    fake_lgpio.gpio_get_chip_info.return_value = (40, "gpiochip4", "pinctrl-rp1")
    fake_lgpio.gpio_read.return_value = 0

    monkeypatch.setattr(lpt, "_JETSON_GPIO", None)
    monkeypatch.setattr(lpt, "_RPI_GPIO", None)
    monkeypatch.setattr(lpt, "GPIO", None)
    monkeypatch.setattr(lpt, "_LGPIO", fake_lgpio)
    monkeypatch.setattr(lpt, "_GPIO_AVAILABLE", True)

    tx = lpt.LoRaPersonTransmitter()
    assert tx._setup_gpio() is True
    assert isinstance(tx._gpio, lpt._LgpioAdapter)
    # Default BOARD pins: SCK=23->11, MOSI=37->26, MISO=22->25, CS=24->8, RST=18->24
    fake_lgpio.gpio_claim_output.assert_any_call(7, 11, 0)
    fake_lgpio.gpio_claim_output.assert_any_call(7, 26, 0)
    fake_lgpio.gpio_claim_input.assert_any_call(7, 25)
    fake_lgpio.gpio_claim_output.assert_any_call(7, 8, 1)
    fake_lgpio.gpio_claim_output.assert_any_call(7, 24, 1)
    tx.cleanup()
    fake_lgpio.gpiochip_close.assert_called_with(7)


def test_system_info_ncnn_and_pi5_camera_description():
    ncnn_meta = parse_model_metadata("yolo11n_ncnn_model", "auto")
    assert ncnn_meta["model_name"] == "YOLO11n"
    assert ncnn_meta["model_family"] == "YOLO11"
    assert "NCNN" in ncnn_meta["backend_label"]

    onnx_meta = parse_model_metadata("yolo11n.onnx", "auto")
    assert onnx_meta["model_name"] == "YOLO11n"
    assert "ONNX" in onnx_meta["backend_label"]

    cam = describe_camera(
        {"type": "libcamera", "model": "imx708", "sensor_id": 1, "width": 1280, "height": 720, "fps": 25},
        video_stats={"backend": "picamera2", "autofocus_supported": True, "connected": True},
    )
    assert "IMX708" in cam["label"]
    assert "picamera2 (CAM1)" in cam["source"]
    assert cam["autofocus_supported"] is True


def test_yolo_detector_accepts_ncnn_model_directory(tmp_path, monkeypatch):
    ncnn_dir = tmp_path / "yolo11n_ncnn_model"
    ncnn_dir.mkdir()
    (ncnn_dir / "model.ncnn.param").write_text("dummy")

    fake_yolo = MagicMock()
    fake_yolo.names = {0: "person"}
    fake_ultralytics = SimpleNamespace(YOLO=MagicMock(return_value=fake_yolo))
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    det = YOLOv8PersonDetector(model_path=str(ncnn_dir), device="cpu", imgsz=416)
    assert det.model_path == str(ncnn_dir)
    info = det.get_info()
    assert "NCNN" in info["backend_label"]


def test_main_cli_siyi_and_pi_overrides(tmp_path):
    from intrusion_system.main import IntrusionDetectionApp, _build_cli_overrides

    siyi_args = SimpleNamespace(siyi=True, pi=False, sensor_id=0, flip=None, source="rtsp://192.168.144.33:8554/main.264", cam=None, model=None)
    siyi_ov = _build_cli_overrides(siyi_args)
    assert siyi_ov["camera"]["type"] == "siyi"
    assert siyi_ov["camera"]["control_host"] == "192.168.144.33"

    cfg_path = Path(__file__).resolve().parents[2] / "config" / "config_pi5.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["detection"]["detector_backend"] = "mock"
    cfg["events"]["storage_root"] = str(tmp_path / "data")
    cfg["events"]["evidence_dir"] = str(tmp_path / "data/events")
    cfg["events"]["database_path"] = str(tmp_path / "data/db/events.db")
    cfg["events"]["detected_intruder_dir"] = str(tmp_path / "detected_intruder")
    cfg["events"]["cloud_sync_enabled"] = False
    cfg["lora"]["enabled"] = False
    cfg["monitoring"]["metrics_export_path"] = str(tmp_path / "data/diagnostics/metrics.json")
    cfg["system"]["log_file"] = str(tmp_path / "data/logs/app.log")
    tmp_cfg = tmp_path / "cfg.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    app_siyi = IntrusionDetectionApp(tmp_cfg, config_overrides=siyi_ov)
    assert app_siyi.config["camera"]["type"] == "siyi"
    assert "sensor_id" not in app_siyi.config["camera"]
    assert app_siyi.siyi_adapter is not None
    assert app_siyi.siyi_adapter.host == "192.168.144.33"

    pi_args = SimpleNamespace(siyi=False, pi=True, sensor_id=1, flip=2, source=None, cam=None, model=None)
    pi_ov = _build_cli_overrides(pi_args)
    assert pi_ov["camera"]["type"] == "csi"
    assert pi_ov["camera"]["sensor_id"] == 1
    assert pi_ov["camera"]["flip_method"] == 2
    app_pi = IntrusionDetectionApp(tmp_cfg, config_overrides=pi_ov)
    assert app_pi.config["camera"]["type"] == "csi"
    assert app_pi.siyi_adapter is None


def test_system_info_reads_siyi_adapter_status():
    from intrusion_system.monitoring.system_info import build_info_from_app

    fake_siyi = SimpleNamespace(get_camera_status=lambda: SimpleNamespace(connected=True))
    fake_app = SimpleNamespace(
        _running=True,
        config_path="config/config_pi5.yaml",
        _metrics_export_path="data/diagnostics/metrics_pi5.json",
        config={
            "system": {"device_id": "pi_node"},
            "camera": {"type": "siyi", "model": "siyi_a8_mini", "source": "rtsp://192.168.144.25:8554/main.264", "width": 1280, "height": 720, "fps": 25},
            "detection": {"detector_backend": "auto", "model_path": "yolo11n_ncnn_model", "imgsz": 416},
            "tracking": {"tracker_type": "iou_centroid"},
            "events": {"cloud_sync_enabled": False},
            "lora": {"enabled": False},
            "zones": {"enabled": True, "mode": "general", "list": []},
        },
        person_detector=None,
        video_source=None,
        metrics=None,
        health_monitor=None,
        siyi_adapter=fake_siyi,
        lora_transmitter=None,
        cloud_uploader=None,
        camera_controller=None,
    )
    info = build_info_from_app(fake_app)
    assert info["camera"]["siyi_control_connected"] is True


def test_run_siyi_live_rtsp_host_extraction():
    from scripts.run_siyi_live import _extract_rtsp_host

    assert _extract_rtsp_host("rtsp://192.168.144.25:8554/main.264") == "192.168.144.25"
    assert _extract_rtsp_host("rtsp://192.168.144.50:8554/main.264") == "192.168.144.50"
    assert _extract_rtsp_host("") == "192.168.144.25"


def test_async_video_writer_release_does_not_deadlock_on_segment_callback(tmp_path):
    from scripts.run_siyi_live import AsyncVideoWriter

    seen_partial = []
    out_mp4 = tmp_path / "out.mp4"
    writer_holder = {}

    def on_done(done_path):
        seen_partial.append((done_path, writer_holder["w"].active_partial_path()))

    writer = AsyncVideoWriter(
        str(out_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (160, 120),
        segment_seconds=0.0,
        on_segment_finalized=on_done,
    )
    writer_holder["w"] = writer
    assert writer.isOpened()
    writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    import time
    time.sleep(0.2)
    finalized = writer.release()
    assert finalized == out_mp4.resolve()
    assert len(seen_partial) == 1
    assert seen_partial[0][1] is None
