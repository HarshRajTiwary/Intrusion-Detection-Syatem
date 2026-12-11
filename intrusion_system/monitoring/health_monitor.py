"""System health aggregation: evaluates multi-subsystem states and reports operational readiness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import logging
import os
import time
from typing import Any, Optional

from intrusion_system.camera.video_source import VideoSource
from intrusion_system.events.retention import RetentionManager
from intrusion_system.imaging.image_quality import ImageQualityMetrics


class SystemHealthState(Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class HealthReport:
    """Consolidated system status report."""
    state: SystemHealthState
    timestamp: float
    video_source_connected: bool
    scene_quality: str
    storage_free_mb: float
    storage_used_pct: float
    warnings: list[str]
    errors: list[str]


class HealthMonitor:
    """Monitors end-to-end operational health across camera, vision, and storage subsystems."""

    def __init__(
        self,
        video_source: VideoSource,
        retention_manager: RetentionManager,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.video_source = video_source
        self.retention = retention_manager
        self.logger = logger or logging.getLogger(__name__)

        self._latest_quality: Optional[ImageQualityMetrics] = None
        self._last_inference_timestamp = time.time()
        self._camera_control_online = False
        self._inference_skipped = False

    def update_scene_quality(self, metrics: ImageQualityMetrics) -> None:
        self._latest_quality = metrics

    def update_inference_activity(self, skipped: bool = False) -> None:
        self._last_inference_timestamp = time.time()
        self._inference_skipped = skipped

    def update_camera_control_status(self, is_online: bool) -> None:
        self._camera_control_online = is_online

    def get_health_report(self) -> HealthReport:
        """Evaluates health criteria and determines the overall operational state."""
        warnings: list[str] = []
        errors: list[str] = []

        # 1. Video Source Health
        is_connected = self.video_source.is_connected()
        if not is_connected:
            errors.append("Video source disconnected or unreachable.")

        # 2. Scene / Imaging Health
        quality_label = "UNKNOWN"
        if self._latest_quality is not None:
            quality_label = self._latest_quality.quality_label
            if self._latest_quality.is_degraded:
                warnings.append(f"Visual scene degraded: {quality_label} (brightness={self._latest_quality.brightness:.1f}, sharpness={self._latest_quality.sharpness:.1f})")

        # 3. Storage Health
        storage_status = self.retention.check_storage()
        if storage_status.is_critical:
            errors.append(f"Storage critical: {storage_status.free_mb:.1f} MB free ({storage_status.used_percent:.1f}% used).")
        elif storage_status.is_warning:
            warnings.append(f"Storage warning: {storage_status.free_mb:.1f} MB free ({storage_status.used_percent:.1f}% used).")

        # 4. Inference vitality
        elapsed_inference = time.time() - self._last_inference_timestamp
        if elapsed_inference > 10.0:
            warnings.append(f"Inference pipeline inactive for {elapsed_inference:.1f}s.")

        # Aggregate State Determination
        if errors:
            state = SystemHealthState.UNAVAILABLE
        elif warnings:
            state = SystemHealthState.DEGRADED
        else:
            state = SystemHealthState.HEALTHY

        return HealthReport(
            state=state,
            timestamp=time.time(),
            video_source_connected=is_connected,
            scene_quality=quality_label,
            storage_free_mb=round(storage_status.free_mb, 1),
            storage_used_pct=round(storage_status.used_percent, 1),
            warnings=warnings,
            errors=errors,
        )
