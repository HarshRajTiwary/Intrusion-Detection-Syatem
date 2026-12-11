"""High-level Camera Controller orchestrating the coarse-to-fine surveillance cycle."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import time
from typing import Any, Optional

import numpy as np

from intrusion_system.camera.siyi_adapter import SiyiAdapter
from intrusion_system.imaging.evidence_crop import EvidenceCropper


class ControllerState(Enum):
    OVERVIEW = "OVERVIEW"
    SLEWING = "SLEWING"
    ZOOMING = "ZOOMING"
    SETTLING = "SETTLING"
    CAPTURING = "CAPTURING"
    RETURNING = "RETURNING"


@dataclass
class ZoomEvidenceResult:
    """Captured image assets from a zoom cycle."""
    overview_image: np.ndarray
    zoomed_or_cropped_image: np.ndarray
    is_optical_zoom: bool
    zoom_factor: float
    gimbal_yaw: float
    gimbal_pitch: float


class CameraController:
    """Manages pan/tilt/zoom automation, settling delays, oscillation damping, and fallback cropping."""

    def __init__(
        self,
        siyi_adapter: Optional[SiyiAdapter] = None,
        digital_source: Optional[Any] = None,
        hfov_deg: float = 65.0,
        vfov_deg: float = 38.0,
        overview_yaw_deg: float = 0.0,
        overview_pitch_deg: float = -15.0,
        settle_time_seconds: float = 1.2,
        rate_limit_sec: float = 0.4,
        return_to_overview: bool = False,
        auto_follow: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.siyi_adapter = siyi_adapter
        self.digital_source = digital_source
        self.hfov_deg = hfov_deg
        self.vfov_deg = vfov_deg
        self.overview_yaw_deg = overview_yaw_deg
        self.overview_pitch_deg = overview_pitch_deg
        self.settle_time_seconds = settle_time_seconds
        self.rate_limit_sec = rate_limit_sec
        self.return_to_overview = bool(return_to_overview)
        self.auto_follow = bool(auto_follow)
        self.logger = logger or logging.getLogger(__name__)

        self.state = ControllerState.OVERVIEW
        self.cropper = EvidenceCropper(padding_ratio=0.25)
        self._last_cmd_time = 0.0
        self._current_target_id: Optional[int] = None
        self._settle_start_time = 0.0
        self._current_yaw = overview_yaw_deg
        self._current_pitch = overview_pitch_deg

    def start(self) -> None:
        """Initializes adapter without moving the gimbal unless return_to_overview is enabled."""
        if self.siyi_adapter:
            connected = self.siyi_adapter.connect()
            if connected:
                if self.return_to_overview:
                    self.restore_overview()
                else:
                    att = self.siyi_adapter.get_gimbal_attitude()
                    if att is not None:
                        self._current_yaw = float(att.yaw)
                        self._current_pitch = float(att.pitch)

    def stop(self) -> None:
        """Stops gimbal motion (if any) and disconnects."""
        if self.siyi_adapter:
            if self.return_to_overview:
                self.restore_overview()
            else:
                self.siyi_adapter.stop_gimbal()
            self.siyi_adapter.disconnect()

    def restore_overview(self) -> None:
        """Returns camera to predefined overview angle."""
        self.logger.info("Restoring camera to overview position (yaw=%.1f, pitch=%.1f)", self.overview_yaw_deg, self.overview_pitch_deg)
        if self.siyi_adapter:
            self.siyi_adapter.stop_gimbal()
            self.siyi_adapter.center()
            self.siyi_adapter.reset_zoom()
        elif self.digital_source is not None and hasattr(self.digital_source, "reset_digital_zoom"):
            self.digital_source.reset_digital_zoom()
        self._current_yaw = self.overview_yaw_deg
        self._current_pitch = self.overview_pitch_deg
        self.state = ControllerState.OVERVIEW
        self._current_target_id = None

    def manual_nudge(self, delta_yaw: float = 0.0, delta_pitch: float = 0.0) -> tuple[float, float]:
        """Manually nudges the gimbal via hardware rate pulses (CMD 0x07) or digital ROI pan."""
        target_yaw = max(-135.0, min(135.0, self._current_yaw + delta_yaw))
        target_pitch = max(-90.0, min(25.0, self._current_pitch + delta_pitch))

        self._current_yaw = target_yaw
        self._current_pitch = target_pitch

        # Convert angular step to proportional motor speed pulse
        # Standard tap: speed 45 for 250ms gives ~5 degrees of mechanical rotation
        yaw_speed = 0
        if delta_yaw < -0.1:
            yaw_speed = -45
        elif delta_yaw > 0.1:
            yaw_speed = 45

        pitch_speed = 0
        if delta_pitch > 0.1:
            pitch_speed = 45
        elif delta_pitch < -0.1:
            pitch_speed = -45

        if self.siyi_adapter:
            self.siyi_adapter.pulse_gimbal_rotation(yaw_speed, pitch_speed, duration_sec=0.25)
        elif self.digital_source is not None and hasattr(self.digital_source, "pan_digital_roi"):
            self.digital_source.pan_digital_roi(delta_x=delta_yaw / 25.0, delta_y=-delta_pitch / 25.0)
        self.state = ControllerState.SLEWING
        self.logger.info("Manual gimbal pulse: yaw_speed=%d, pitch_speed=%d (pose: %.1f°, %.1f°)",
                         yaw_speed, pitch_speed, target_yaw, target_pitch)
        return (target_yaw, target_pitch)

    def center_gimbal(self) -> tuple[float, float]:
        """Recenters the gimbal to forward/overview position (CMD 0x08) or centers digital ROI."""
        if self.siyi_adapter:
            self.siyi_adapter.stop_gimbal()
            self.siyi_adapter.center()
        elif self.digital_source is not None and hasattr(self.digital_source, "center_digital_roi"):
            self.digital_source.center_digital_roi()
        self._current_yaw = self.overview_yaw_deg
        self._current_pitch = self.overview_pitch_deg
        self.state = ControllerState.OVERVIEW
        self.logger.info("Gimbal recentered: yaw=%.1f°, pitch=%.1f°", self.overview_yaw_deg, self.overview_pitch_deg)
        return (self.overview_yaw_deg, self.overview_pitch_deg)

    def manual_zoom_in(self, step: float = 0.2) -> float:
        """Triggers smooth stepped zoom in with autofocus (SIYI) or digital ROI zoom (Pi Cam)."""
        if self.siyi_adapter:
            lvl = self.siyi_adapter.zoom_in(step=step)
            self.logger.info("Smooth zoom in -> %.1f×", lvl)
            return lvl
        if self.digital_source is not None and hasattr(self.digital_source, "zoom_in"):
            lvl = self.digital_source.zoom_in(step=step)
            self.logger.info("Digital ROI zoom in -> %.1f×", lvl)
            return lvl
        return 1.0

    def manual_zoom_out(self, step: float = 0.2) -> float:
        """Triggers smooth stepped zoom out with autofocus (SIYI) or digital ROI zoom (Pi Cam)."""
        if self.siyi_adapter:
            lvl = self.siyi_adapter.zoom_out(step=step)
            self.logger.info("Smooth zoom out -> %.1f×", lvl)
            return lvl
        if self.digital_source is not None and hasattr(self.digital_source, "zoom_out"):
            lvl = self.digital_source.zoom_out(step=step)
            self.logger.info("Digital ROI zoom out -> %.1f×", lvl)
            return lvl
        return 1.0

    def reset_zoom(self) -> float:
        """Resets zoom to 1.0x (wide overview). Returns new zoom level."""
        if self.siyi_adapter:
            lvl = self.siyi_adapter.reset_zoom()
            self.logger.info("Zoom reset to 1.0×")
            return lvl
        if self.digital_source is not None and hasattr(self.digital_source, "reset_digital_zoom"):
            lvl = self.digital_source.reset_digital_zoom()
            self.logger.info("Digital ROI zoom reset to 1.0×")
            return lvl
        return 1.0

    def set_zoom(self, zoom_level: float) -> float:
        """Sets explicit zoom factor for SIYI or digital ROI video source."""
        if self.siyi_adapter:
            lvl = self.siyi_adapter.set_absolute_zoom(zoom_level)
            self.logger.info("Zoom set -> %.1f×", lvl)
            return lvl
        if self.digital_source is not None and hasattr(self.digital_source, "set_digital_zoom"):
            lvl = self.digital_source.set_digital_zoom(zoom_level)
            self.logger.info("Digital ROI zoom set -> %.1f×", lvl)
            return lvl
        return 1.0

    def get_zoom_status(self) -> dict[str, Any]:
        """Returns truthful active zoom mode, magnification level, and ROI pan state."""
        if self.siyi_adapter:
            st = self.siyi_adapter.get_camera_status()
            return {
                "zoom_level": float(st.current_zoom_level),
                "max_zoom_level": float(st.max_zoom_level),
                "mode": "optical" if self.siyi_adapter.is_optical_zoom_supported() else "digital",
                "pan_x": round(self._current_yaw, 2),
                "pan_y": round(self._current_pitch, 2),
                "autofocus_supported": True,
            }
        if self.digital_source is not None and hasattr(self.digital_source, "get_digital_zoom_status"):
            zs = self.digital_source.get_digital_zoom_status()
            af_ok = bool(getattr(self.digital_source, "autofocus_supported", False))
            return {
                "zoom_level": float(zs["zoom_level"]),
                "max_zoom_level": float(zs["max_zoom_level"]),
                "mode": "digital_roi",
                "pan_x": float(zs["pan_x"]),
                "pan_y": float(zs["pan_y"]),
                "autofocus_supported": af_ok,
            }
        return {
            "zoom_level": 1.0,
            "max_zoom_level": 1.0,
            "mode": "none",
            "pan_x": 0.0,
            "pan_y": 0.0,
            "autofocus_supported": False,
        }

    def get_zoom_level(self) -> float:
        """Returns current effective zoom magnification (>= 1.0)."""
        return float(self.get_zoom_status().get("zoom_level", 1.0))

    def manual_stop_zoom(self) -> None:
        """Stops manual zoom."""
        if self.siyi_adapter:
            self.siyi_adapter.stop_zoom()

    def manual_autofocus(self) -> None:
        """Triggers camera autofocus routine (SIYI CMD 0x04 or Pi Cam Module 3 VCM)."""
        if self.siyi_adapter:
            self.siyi_adapter.trigger_autofocus()
            self.logger.info("Manual autofocus triggered")
        elif self.digital_source is not None and hasattr(self.digital_source, "trigger_autofocus"):
            if self.digital_source.trigger_autofocus():
                self.logger.info("Hardware CSI autofocus triggered")

    def manual_focus_near(self, duration_sec: float = 0.2) -> None:
        """Nudges manual focus closer (macro direction)."""
        if self.siyi_adapter:
            self.siyi_adapter.pulse_manual_focus(-1, duration_sec=duration_sec)
            self.logger.info("Manual focus near step pulsed")
        elif self.digital_source is not None and hasattr(self.digital_source, "focus_near"):
            pos = self.digital_source.focus_near()
            if pos is not None:
                self.logger.info("CSI manual focus near -> %.2f dioptres", pos)

    def manual_focus_far(self, duration_sec: float = 0.2) -> None:
        """Nudges manual focus farther (infinity direction)."""
        if self.siyi_adapter:
            self.siyi_adapter.pulse_manual_focus(1, duration_sec=duration_sec)
            self.logger.info("Manual focus far step pulsed")
        elif self.digital_source is not None and hasattr(self.digital_source, "focus_far"):
            pos = self.digital_source.focus_far()
            if pos is not None:
                self.logger.info("CSI manual focus far -> %.2f dioptres", pos)

    def center_on_target(
        self,
        target_center_x: float,
        target_center_y: float,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """Calculates angular offset and aims gimbal toward target when auto_follow is enabled."""
        if not self.auto_follow:
            return False
        now = time.time()
        if now - self._last_cmd_time < self.rate_limit_sec:
            return False

        # Relative offset from image center [-0.5, 0.5]
        norm_dx = (target_center_x - frame_width / 2.0) / float(frame_width)
        norm_dy = (target_center_y - frame_height / 2.0) / float(frame_height)

        # Skip tiny adjustments to avoid jitter
        if abs(norm_dx) < 0.05 and abs(norm_dy) < 0.05:
            return False

        delta_yaw = norm_dx * self.hfov_deg
        delta_pitch = -norm_dy * self.vfov_deg

        if self.siyi_adapter:
            ys = int(np.clip(norm_dx * 60, -75, 75))
            ps = int(np.clip(-norm_dy * 60, -75, 75))
            self.siyi_adapter.pulse_gimbal_rotation(ys, ps, duration_sec=0.2)
            self._last_cmd_time = now
            self.state = ControllerState.SLEWING
            return True

        return False

    def capture_evidence(
        self,
        current_frame: np.ndarray,
        target_bbox: tuple[float, float, float, float],
        target_id: int,
        confidence: float,
        timestamp_str: str,
        threat_category: Optional[str] = None,
        class_name: Optional[str] = None,
    ) -> ZoomEvidenceResult:
        """Captures full overview image and cropped/zoomed target evidence."""
        # Save pristine overview
        overview = current_frame.copy()

        gimbal_yaw = 0.0
        gimbal_pitch = self.overview_pitch_deg
        if self.siyi_adapter:
            att = self.siyi_adapter.get_camera_status().attitude
            if att:
                gimbal_yaw = att.yaw
                gimbal_pitch = att.pitch

        # A supplied frame is not proof of a completed optical zoom cycle.
        # Always provide a derived crop until fresh-frame zoom feedback is integrated.
        zoomed_evidence = self.cropper.crop_target(
            frame=current_frame, bbox=target_bbox, confidence=confidence,
            track_id=target_id, timestamp_str=timestamp_str,
            threat_category=threat_category, class_name=class_name,
        )
        is_optical = False
        zoom_factor = 1.0

        return ZoomEvidenceResult(
            overview_image=overview,
            zoomed_or_cropped_image=zoomed_evidence,
            is_optical_zoom=is_optical,
            zoom_factor=zoom_factor,
            gimbal_yaw=gimbal_yaw,
            gimbal_pitch=gimbal_pitch,
        )
