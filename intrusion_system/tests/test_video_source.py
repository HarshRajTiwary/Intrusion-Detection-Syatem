"""Unit tests for VideoSource implementations."""

from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import pytest

from intrusion_system.camera.video_source import (
    CSIArgusVideoSource,
    FileVideoSource,
    FramePacket,
    PiLibcameraVideoSource,
    SyntheticVideoSource,
    create_video_source,
)


def test_synthetic_video_source():
    src = SyntheticVideoSource(width=320, height=240, fps=50, spawn_person=True)
    assert src.start() is True
    assert src.is_connected() is True

    packet = src.read(timeout=1.0)
    assert packet is not None
    assert isinstance(packet, FramePacket)
    assert packet.width == 320
    assert packet.height == 240
    assert packet.frame_id == 1
    assert packet.image.shape == (240, 320, 3)
    assert packet.is_corrupted is False

    stats = src.get_stats()
    assert stats["frame_id"] == 1
    src.stop()
    assert src.is_connected() is False


def test_file_video_source():
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        # Generate a 10-frame dummy MP4 file
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, 25.0, (160, 120))
        for i in range(10):
            frame = np.full((120, 160, 3), i * 20, dtype=np.uint8)
            writer.write(frame)
        writer.release()

        file_src = FileVideoSource(file_path=tmp_path, loop=False, real_time=False)
        assert file_src.start() is True

        read_count = 0
        while True:
            pkt = file_src.read(timeout=0.2)
            if pkt is None:
                break
            read_count += 1
            assert pkt.width == 160
            assert pkt.height == 120

        assert read_count == 10
        file_src.stop()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def test_video_source_factory():
    cfg = {
        "camera": {
            "type": "synthetic",
            "width": 320,
            "height": 240,
            "fps": 30,
        }
    }
    src = create_video_source(cfg)
    assert isinstance(src, SyntheticVideoSource)
    assert src.start() is True
    pkt = src.read(timeout=0.5)
    assert pkt is not None
    src.stop()


def test_csi_video_source_factory():
    from unittest.mock import patch

    cfg = {
        "camera": {
            "type": "csi",
            "sensor_id": 0,
            "width": 640,
            "height": 480,
            "fps": 30,
        }
    }
    with patch("intrusion_system.camera.video_source.is_jetson_platform", return_value=True):
        src_jetson = create_video_source(cfg)
        assert isinstance(src_jetson, CSIArgusVideoSource)
        assert src_jetson.sensor_id == 0
        assert src_jetson.width == 640
        assert src_jetson.height == 480
        assert src_jetson.target_fps == 30

    with patch("intrusion_system.camera.video_source.is_jetson_platform", return_value=False):
        src_pi = create_video_source(cfg)
        assert isinstance(src_pi, PiLibcameraVideoSource)
        assert src_pi.sensor_id == 0
        assert src_pi.width == 640
        assert src_pi.height == 480
        assert src_pi.target_fps == 30

    assert isinstance(create_video_source({"camera": {"type": "libcamera", "sensor_id": 1}}), PiLibcameraVideoSource)
    assert isinstance(create_video_source({"camera": {"type": "nvargus", "sensor_id": 0}}), CSIArgusVideoSource)


def test_csi_video_source_mock_stream():
    from unittest.mock import MagicMock, patch

    width, height = 160, 120
    frame_bytes = width * height * 3
    dummy_frame = np.full((height, width, 3), 128, dtype=np.uint8).tobytes()

    mock_proc = MagicMock()
    mock_proc.poll.return_value = None
    mock_proc.stdout.read.return_value = dummy_frame

    with patch("subprocess.Popen", return_value=mock_proc):
        src = CSIArgusVideoSource(sensor_id=0, width=width, height=height, target_fps=30)
        assert src.start() is True
        assert src.is_connected() is True

        pkt = src.read(timeout=1.0)
        assert pkt is not None
        assert pkt.width == width
        assert pkt.height == height
        assert pkt.image.shape == (height, width, 3)

        stats = src.get_stats()
        assert stats["frame_id"] >= 1
        src.stop()
        assert src.is_connected() is False

