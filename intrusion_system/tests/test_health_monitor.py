"""Unit tests for the health monitor and system state assessment."""

from unittest.mock import MagicMock
import numpy as np
import pytest

from intrusion_system.camera.video_source import SyntheticVideoSource
from intrusion_system.events.retention import RetentionManager, StorageStatus
from intrusion_system.imaging.image_quality import ImageQualityMetrics
from intrusion_system.monitoring.health_monitor import HealthMonitor, SystemHealthState


def test_health_monitor_evaluations():
    mock_src = MagicMock()
    mock_src.is_connected.return_value = True

    mock_ret = MagicMock()
    mock_ret.check_storage.return_value = StorageStatus(
        total_bytes=1000,
        used_bytes=500,
        free_bytes=500,
        used_percent=50.0,
        free_mb=5000.0,
        is_critical=False,
        is_warning=False,
    )

    monitor = HealthMonitor(video_source=mock_src, retention_manager=mock_ret)
    rep1 = monitor.get_health_report()
    assert rep1.state == SystemHealthState.HEALTHY
    assert len(rep1.errors) == 0

    # 1. Disconnected video stream -> UNAVAILABLE
    mock_src.is_connected.return_value = False
    rep2 = monitor.get_health_report()
    assert rep2.state == SystemHealthState.UNAVAILABLE
    assert any("disconnected" in e.lower() for e in rep2.errors)

    # 2. Degraded scene quality -> DEGRADED
    mock_src.is_connected.return_value = True
    degraded_metrics = ImageQualityMetrics(
        brightness=10.0,
        contrast=5.0,
        sharpness=10.0,
        is_underexposed=True,
        is_degraded=True,
        quality_label="LOW_LIGHT",
    )
    monitor.update_scene_quality(degraded_metrics)
    rep3 = monitor.get_health_report()
    assert rep3.state == SystemHealthState.DEGRADED
    assert any("degraded" in w.lower() for w in rep3.warnings)
