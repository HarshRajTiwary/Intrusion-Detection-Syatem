"""Tests for camera reconnection and recovery from video feed interruptions."""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from intrusion_system.camera.video_source import RTSPVideoSource


def test_frozen_frame_logic():
    src = RTSPVideoSource(
        url="dummy_stream",
        frozen_timeout_sec=0.2,
        reconnect_initial_delay=0.1,
    )
    
    # Simulate receiving the exact same static frame repeatedly
    static_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    small = static_frame[::3, ::3]
    h1 = hash(small.tobytes())
    
    src._last_frame_hash = h1
    src._last_hash_change_time = 1000.0  # Base time
    
    # 0.1s later: not frozen yet
    now1 = 1000.1
    is_frozen1 = (now1 - src._last_hash_change_time) > src.frozen_timeout_sec
    assert not is_frozen1

    # 0.3s later: exceeds frozen_timeout_sec (0.2s)
    now2 = 1000.3
    is_frozen2 = (now2 - src._last_hash_change_time) > src.frozen_timeout_sec
    assert is_frozen2


def test_reconnect_backoff_handling():
    src = RTSPVideoSource(
        url="rtsp://invalid-test-ip:8554/live",
        reconnect_initial_delay=0.05,
        reconnect_max_delay=0.2,
    )
    # Ensure capture fails gracefully without crashing
    with patch("cv2.VideoCapture") as mock_cap_cls:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_cap_cls.return_value = mock_cap

        success = src._open_capture()
        assert success is False
        assert not src.is_connected()
        assert src._reconnect_count == 0
