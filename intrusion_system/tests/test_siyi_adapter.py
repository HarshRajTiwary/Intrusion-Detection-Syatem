"""Unit tests for the SIYI camera adapter and camera controller."""

import socket
import struct
import threading
import time

import numpy as np
import pytest

from intrusion_system.camera.camera_controller import CameraController
from intrusion_system.camera.siyi_adapter import (
    CMD_ACQUIRE_ATTITUDE,
    CMD_CENTER,
    CMD_FIRMWARE_VER,
    SiyiAdapter,
    crc16_xmodem,
)


def test_crc16_xmodem():
    # Known CRC-16/XMODEM test vector
    test_bytes = b"123456789"
    crc = crc16_xmodem(test_bytes)
    assert crc == 0x31C3


def test_siyi_packet_structure():
    adapter = SiyiAdapter(host="127.0.0.1", port=37260)
    pkt = adapter._build_packet(CMD_CENTER, b"\x01")
    assert pkt[0] == 0x55
    assert pkt[1] == 0x66
    assert pkt[7] == CMD_CENTER
    # Check packet CRC
    body = pkt[:-2]
    expected_crc = crc16_xmodem(body)
    actual_crc = struct.unpack("<H", pkt[-2:])[0]
    assert actual_crc == expected_crc


def test_siyi_udp_mock_communication():
    # Spin up mock UDP SIYI camera server on local ephemeral port
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server_sock.bind(("127.0.0.1", 0))
    port = server_sock.getsockname()[1]

    running = True

    def mock_server_loop():
        server_sock.settimeout(0.5)
        while running:
            try:
                data, addr = server_sock.recvfrom(1024)
                if len(data) >= 8 and data[0] == 0x55 and data[1] == 0x66:
                    cmd_id = data[7]
                    seq = struct.unpack("<H", data[4:6])[0]
                    if cmd_id == CMD_FIRMWARE_VER:
                        # Return firmware v2.4.1
                        payload = bytes([2, 4, 1, 0])
                        body = b"\x55\x66\x01" + struct.pack("<HH", len(payload), seq) + bytes([cmd_id]) + payload
                        resp = body + struct.pack("<H", crc16_xmodem(body))
                        server_sock.sendto(resp, addr)
                    elif cmd_id == CMD_ACQUIRE_ATTITUDE:
                        # Return yaw=15.0 deg (150 units), pitch=-10.0 deg (-100 units), roll=0
                        payload = struct.pack("<hhh", 150, -100, 0)
                        body = b"\x55\x66\x01" + struct.pack("<HH", len(payload), seq) + bytes([cmd_id]) + payload
                        resp = body + struct.pack("<H", crc16_xmodem(body))
                        server_sock.sendto(resp, addr)
            except socket.timeout:
                continue
            except Exception:
                break

    th = threading.Thread(target=mock_server_loop, daemon=True)
    th.start()

    try:
        adapter = SiyiAdapter(host="127.0.0.1", port=port, command_timeout=0.8)
        assert adapter.connect() is True
        status = adapter.get_camera_status()
        assert status.connected is True
        assert status.firmware_version == "v2.4.1"

        att = adapter.get_gimbal_attitude()
        assert att is not None
        assert pytest.approx(att.yaw, 0.1) == 15.0
        assert pytest.approx(att.pitch, 0.1) == -10.0

        adapter.disconnect()
    finally:
        running = False
        time.sleep(0.1)
        server_sock.close()


def test_camera_controller_crop_fallback():
    controller = CameraController(siyi_adapter=None, overview_pitch_deg=-15.0)
    frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    bbox = (200.0, 150.0, 300.0, 350.0)

    result = controller.capture_evidence(
        current_frame=frame,
        target_bbox=bbox,
        target_id=42,
        confidence=0.92,
        timestamp_str="2026-10-22 15:00:00",
    )

    assert result.overview_image.shape == (480, 640, 3)
    assert not result.is_optical_zoom
    assert result.zoomed_or_cropped_image.shape[0] > 100
    assert result.zoomed_or_cropped_image.shape[1] > 50


def test_camera_controller_manual_nudge_and_center():
    controller = CameraController(siyi_adapter=None, overview_yaw_deg=0.0, overview_pitch_deg=-15.0)
    # Initial pose
    assert controller._current_yaw == 0.0
    assert controller._current_pitch == -15.0

    # Nudge left (yaw -5)
    yaw, pitch = controller.manual_nudge(delta_yaw=-5.0, delta_pitch=0.0)
    assert yaw == -5.0
    assert pitch == -15.0

    # Nudge up (pitch +5)
    yaw, pitch = controller.manual_nudge(delta_yaw=0.0, delta_pitch=5.0)
    assert yaw == -5.0
    assert pitch == -10.0

    # Clamp limit test (yaw max +135)
    yaw, pitch = controller.manual_nudge(delta_yaw=200.0, delta_pitch=0.0)
    assert yaw == 135.0

    # Recenter gimbal
    yaw, pitch = controller.center_gimbal()
    assert yaw == 0.0
    assert pitch == -15.0


def test_hud_renderer_gimbal_notification():
    from intrusion_system.interface.hud_renderer import HudRenderer
    hud = HudRenderer()
    hud.notify_gimbal("PAN LEFT (-5°)")
    assert hud._last_gimbal_notice == "PAN LEFT (-5°)"
    assert hud._gimbal_notice_time > 0.0

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rendered = hud.render(
        frame=frame,
        tracks=[],
        detections=[],
        zones=[],
        motion_score=0.0,
        fps=25.0,
        latency_ms=15.0,
    )
    assert rendered.shape == (480, 640, 3)


def test_siyi_smooth_stepped_zoom_and_focus():
    from intrusion_system.camera.siyi_adapter import (
        CMD_ABSOLUTE_ZOOM,
        CMD_AUTOFOCUS,
        CMD_MANUAL_FOCUS,
    )

    adapter = SiyiAdapter(host="127.0.0.1", port=37260)

    # Initial state
    assert adapter.get_camera_status().current_zoom_level == 1.0
    assert adapter.get_camera_status().max_zoom_level == 6.0

    # Test stepped zoom in (+0.2x)
    lvl = adapter.zoom_in(0.2)
    assert lvl == 1.2
    assert adapter.get_camera_status().current_zoom_level == 1.2

    # Step zoom again
    lvl = adapter.zoom_in(0.5)
    assert lvl == 1.7

    # Zoom out (-0.2x)
    lvl = adapter.zoom_out(0.2)
    assert lvl == 1.5

    # Clamping at lower bound (1.0x)
    lvl = adapter.zoom_out(2.0)
    assert lvl == 1.0

    # Clamping at upper bound (6.0x)
    lvl = adapter.set_absolute_zoom(10.0)
    assert lvl == 6.0

    # Reset zoom
    lvl = adapter.reset_zoom()
    assert lvl == 1.0

    # Packet verification for CMD_ABSOLUTE_ZOOM (0x0F)
    pkt_zoom = adapter._build_packet(CMD_ABSOLUTE_ZOOM, bytes([2, 5]))
    assert pkt_zoom[7] == CMD_ABSOLUTE_ZOOM
    assert pkt_zoom[8:10] == bytes([2, 5])

    # Packet verification for CMD_AUTOFOCUS (0x04)
    pkt_af = adapter._build_packet(CMD_AUTOFOCUS, b"\x01")
    assert pkt_af[7] == CMD_AUTOFOCUS

    # Packet verification for CMD_MANUAL_FOCUS (0x06)
    pkt_mf = adapter._build_packet(CMD_MANUAL_FOCUS, b"\x01")
    assert pkt_mf[7] == CMD_MANUAL_FOCUS


def test_camera_controller_zoom_and_focus_controls():
    adapter = SiyiAdapter(host="127.0.0.1", port=37260)
    controller = CameraController(siyi_adapter=adapter)

    # Verify controller delegations
    z1 = controller.manual_zoom_in(step=0.2)
    assert z1 == 1.2

    z2 = controller.manual_zoom_out(step=0.2)
    assert z2 == 1.0

    z3 = controller.reset_zoom()
    assert z3 == 1.0

    # Autofocus and manual focus calls shouldn't raise errors
    controller.manual_autofocus()
    controller.manual_focus_near(duration_sec=0.01)
    controller.manual_focus_far(duration_sec=0.01)


def test_manual_only_gimbal_never_auto_follows_or_recenters():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    mock_siyi = MagicMock()
    mock_siyi.connect.return_value = True
    mock_siyi.get_gimbal_attitude.return_value = SimpleNamespace(yaw=22.5, pitch=-8.0)

    controller = CameraController(siyi_adapter=mock_siyi)
    assert controller.auto_follow is False
    assert controller.return_to_overview is False

    controller.start()
    mock_siyi.center.assert_not_called()
    mock_siyi.reset_zoom.assert_not_called()
    assert controller._current_yaw == pytest.approx(22.5)
    assert controller._current_pitch == pytest.approx(-8.0)

    # Automatic target centering is disabled by default
    assert controller.center_on_target(100.0, 100.0, 1280, 720) is False
    mock_siyi.pulse_gimbal_rotation.assert_not_called()

    # Manual arrow-key nudge still works
    yaw, pitch = controller.manual_nudge(delta_yaw=-5.0, delta_pitch=0.0)
    assert yaw == pytest.approx(17.5)
    assert pitch == pytest.approx(-8.0)
    mock_siyi.pulse_gimbal_rotation.assert_called_once()

    controller.stop()
    mock_siyi.center.assert_not_called()
    mock_siyi.stop_gimbal.assert_called_once()
    mock_siyi.disconnect.assert_called_once()


def test_pipeline_never_auto_slews_gimbal_on_person_detection(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import yaml
    from unittest.mock import MagicMock
    from intrusion_system.detection.person_detector import Detection
    from intrusion_system.main import IntrusionDetectionApp
    import lora_person_transmitter as lpt

    monkeypatch.setattr(lpt, "_GPIO_AVAILABLE", False)
    monkeypatch.setattr(lpt, "_JETSON_GPIO", None)
    monkeypatch.setattr(lpt, "_RPI_GPIO", None)
    monkeypatch.setattr(lpt, "GPIO", None)
    monkeypatch.setattr(lpt, "_LGPIO", None)

    mock_siyi = MagicMock()
    mock_siyi.connect.return_value = True
    mock_siyi.get_gimbal_attitude.return_value = SimpleNamespace(yaw=10.0, pitch=-5.0)
    mock_siyi.get_camera_status.return_value = SimpleNamespace(
        connected=True, current_zoom_level=1.0, max_zoom_level=6.0,
        attitude=SimpleNamespace(yaw=10.0, pitch=-5.0),
    )
    mock_siyi.is_optical_zoom_supported.return_value = False

    cfg = {
        "system": {"display": False, "device_id": "test_gimbal", "log_file": str(tmp_path / "sys.log")},
        "camera": {"type": "synthetic", "width": 320, "height": 240, "fps": 25, "queue_size": 2},
        "imaging": {"adaptive_denoising": False},
        "motion": {"method": "mog2", "detect_shadows": False, "camera_motion_compensation": False, "min_contour_area": 50},
        "detection": {"detector_backend": "mock", "model_path": "mock", "enable_motion_gating": False},
        "tracking": {"track_buffer": 15, "match_thresh": 0.3},
        "temporal_confirmation": {"min_consecutive_detections": 2, "min_duration_seconds": 0.05, "require_motion_overlap": False},
        "zones": {"enabled": True, "mode": "general", "list": []},
        "camera_control": {"enabled": True, "auto_follow": False, "return_to_overview_after_event": False},
        "events": {
            "storage_root": str(tmp_path),
            "database_path": str(tmp_path / "events.db"),
            "evidence_dir": str(tmp_path / "events"),
            "detected_intruder_dir": str(tmp_path / "gallery"),
            "record_video_clips": False,
            "cloud_sync_enabled": False,
        },
        "lora": {"enabled": False},
        "monitoring": {"metrics_export_path": str(tmp_path / "metrics.json")},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    app = IntrusionDetectionApp(config_path=cfg_path)
    app.siyi_adapter = mock_siyi
    app.camera_controller.siyi_adapter = mock_siyi
    app.person_detector.set_next_detections([
        Detection(bbox=(20.0, 20.0, 80.0, 160.0), confidence=0.95, class_name="person", class_id=0)
    ])
    t = threading.Thread(target=app.start, daemon=True)
    t.start()
    time.sleep(0.5)
    app.stop()
    t.join(timeout=2.0)

    assert app.database.count_events() >= 1
    mock_siyi.pulse_gimbal_rotation.assert_not_called()
    mock_siyi.center.assert_not_called()
    mock_siyi.set_attitude.assert_not_called()

