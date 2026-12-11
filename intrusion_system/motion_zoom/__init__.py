"""Motion-Triggered Optical Zoom and Evidence Capture Subsystem."""

from intrusion_system.motion_zoom.motion_tracker import (
    MotionTarget,
    MotionTargetTracker,
)
from intrusion_system.motion_zoom.zoom_capture_controller import (
    CaptureType,
    MotionZoomCaptureController,
    MotionZoomResult,
)
from intrusion_system.motion_zoom.evidence_recorder import (
    MotionEvidenceRecorder,
)

__all__ = [
    "MotionTarget",
    "MotionTargetTracker",
    "CaptureType",
    "MotionZoomCaptureController",
    "MotionZoomResult",
    "MotionEvidenceRecorder",
]
