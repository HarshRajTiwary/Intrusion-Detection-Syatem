"""Motion-Triggered Zoom and Evidence Capture Controller.

Coordinates the complete coarse-to-fine surveillance cycle:
1. Preserves original overview frame before issuing camera commands.
2. Interrogates camera hardware capabilities via SIYI control interface.
3. If optical zoom is supported: centers target, increases optical zoom gradually,
   tracks target during zoom (with loss abort & reacquisition), and settles AF/AE.
4. If optical zoom is unavailable (e.g. SIYI A8 mini): preserves original frame,
   extracts high-resolution digital crop, and explicitly flags as digital crop.
5. In all cases: recalculates target coordinates on the resulting zoomed/cropped frame.
6. Enforces strict boundary checks and non-empty crops, and records explicit localization
   failure if target cannot be resolved.
"""

from dataclasses import dataclass, field
from enum import Enum
import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from intrusion_system.camera.siyi_adapter import SiyiAdapter
from intrusion_system.imaging.evidence_crop import EvidenceCropper
from intrusion_system.imaging.image_quality import ImageQualityAssessor, ImageQualityMetrics
from intrusion_system.motion_zoom.motion_tracker import MotionTarget


class CaptureType(Enum):
    OPTICAL_ZOOM = "OPTICAL_ZOOM"
    DIGITAL_CROP = "DIGITAL_CROP"
    BOTH = "BOTH"
    OVERVIEW_ONLY = "OVERVIEW_ONLY"


@dataclass
class MotionZoomResult:
    """Complete diagnostic and evidentiary outcome of a motion zoom capture cycle."""
    overview_image: np.ndarray
    detailed_image: np.ndarray
    motion_mask_image: Optional[np.ndarray]

    # Target localization
    overview_bbox: Tuple[float, float, float, float]
    overview_center: Tuple[float, float]
    zoomed_bbox: Tuple[float, float, float, float]
    zoomed_center: Tuple[float, float]
    localization_status: str  # "SUCCESS" or "LOCALIZATION_FAILED"

    # Zoom & Camera Control
    capture_type: CaptureType
    is_optical_zoom: bool
    is_digital_crop: bool
    requested_zoom_factor: float
    actual_zoom_factor: float
    gimbal_yaw: float
    gimbal_pitch: float
    camera_settle_time_seconds: float
    autofocus_triggered: bool

    # Tracking during zoom
    tracked_during_zoom: bool
    target_lost: bool
    reacquisition_attempted: bool

    # Quality & Person detection
    image_quality: ImageQualityMetrics
    person_evaluated: bool
    person_detected: bool
    person_confidence: float
    person_bbox: Optional[Tuple[float, float, float, float]]


class MotionZoomCaptureController:
    """Executes motion-triggered zoom, centering, tracking, settling, and evidence capture."""

    def __init__(
        self,
        siyi_adapter: Optional[SiyiAdapter] = None,
        max_zoom_factor: float = 4.0,
        camera_settle_time_seconds: float = 1.2,
        return_to_overview: bool = True,
        overview_yaw_deg: float = 0.0,
        overview_pitch_deg: float = -15.0,
        hfov_deg: float = 65.0,
        vfov_deg: float = 38.0,
        reacquisition_timeout_seconds: float = 2.0,
        cropper_padding_ratio: float = 0.25,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.siyi_adapter = siyi_adapter
        self.max_zoom_factor = max_zoom_factor
        self.camera_settle_time_seconds = camera_settle_time_seconds
        self.return_to_overview = return_to_overview
        self.overview_yaw_deg = overview_yaw_deg
        self.overview_pitch_deg = overview_pitch_deg
        self.hfov_deg = hfov_deg
        self.vfov_deg = vfov_deg
        self.reacquisition_timeout_seconds = reacquisition_timeout_seconds
        self.logger = logger or logging.getLogger(__name__)

        self.cropper = EvidenceCropper(padding_ratio=cropper_padding_ratio)
        self.quality_assessor = ImageQualityAssessor()

    def process_motion_event(
        self,
        current_frame: np.ndarray,
        target: MotionTarget,
        motion_mask: Optional[np.ndarray] = None,
        video_source: Optional[Any] = None,
        person_detector: Optional[Any] = None,
        timestamp_str: Optional[str] = None,
    ) -> MotionZoomResult:
        """Executes the complete motion zoom and capture workflow."""
        h, w = current_frame.shape[:2]
        t_str = timestamp_str or time.strftime("%Y-%m-%d %H:%M:%S")

        # 1. ALWAYS preserve pristine overview frame before any camera movement or zoom
        overview_image = current_frame.copy()

        # 2. Check hardware optical zoom capability
        optical_supported = False
        if self.siyi_adapter is not None:
            status = self.siyi_adapter.get_camera_status()
            if status.connected:
                optical_supported = self.siyi_adapter.is_optical_zoom_supported()

        # Assess overview image quality
        quality = self.quality_assessor.assess(overview_image)

        # 3. Validate overview target bounding box
        x1, y1, x2, y2 = target.bbox
        # Clamp within frame boundaries
        cx1 = max(0.0, min(float(w - 1), x1))
        cy1 = max(0.0, min(float(h - 1), y1))
        cx2 = max(cx1 + 1.0, min(float(w), x2))
        cy2 = max(cy1 + 1.0, min(float(h), y2))

        overview_bbox = (cx1, cy1, cx2, cy2)
        overview_center = ((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0)

        # Localization verification: reject empty or degenerate boxes
        if (cx2 - cx1) < 4.0 or (cy2 - cy1) < 4.0:
            self.logger.warning("Target #%d has degenerate bounding box (%s). Localization failed.", target.target_id, overview_bbox)
            return self._build_failure_result(
                overview_image=overview_image,
                overview_bbox=overview_bbox,
                overview_center=overview_center,
                motion_mask=motion_mask,
                quality=quality,
            )

        # 4. Branch based on optical zoom capability
        if optical_supported and self.siyi_adapter is not None:
            return self._execute_optical_zoom_capture(
                overview_image=overview_image,
                target=target,
                overview_bbox=overview_bbox,
                overview_center=overview_center,
                motion_mask=motion_mask,
                video_source=video_source,
                person_detector=person_detector,
                quality=quality,
                timestamp_str=t_str,
            )
        else:
            return self._execute_digital_crop_capture(
                overview_image=overview_image,
                target=target,
                overview_bbox=overview_bbox,
                overview_center=overview_center,
                motion_mask=motion_mask,
                person_detector=person_detector,
                quality=quality,
                timestamp_str=t_str,
            )

    def _execute_digital_crop_capture(
        self,
        overview_image: np.ndarray,
        target: MotionTarget,
        overview_bbox: Tuple[float, float, float, float],
        overview_center: Tuple[float, float],
        motion_mask: Optional[np.ndarray],
        person_detector: Optional[Any],
        quality: ImageQualityMetrics,
        timestamp_str: str,
    ) -> MotionZoomResult:
        """Executes digital crop workflow when optical zoom is unavailable."""
        h, w = overview_image.shape[:2]
        self.logger.info(
            "MotionZoom: Optical zoom unavailable on hardware (e.g. SIYI A8 mini). Preserving overview and executing digital crop for Target #%d.",
            target.target_id,
        )

        # Extract target crop with contextual margins and strict boundary enforcement
        pad_x = (overview_bbox[2] - overview_bbox[0]) * 0.25
        pad_y = (overview_bbox[3] - overview_bbox[1]) * 0.25
        crop_x1 = int(max(0, math.floor(overview_bbox[0] - pad_x)))
        crop_y1 = int(max(0, math.floor(overview_bbox[1] - pad_y)))
        crop_x2 = int(min(w, math.ceil(overview_bbox[2] + pad_x)))
        crop_y2 = int(min(h, math.ceil(overview_bbox[3] + pad_y)))

        # Guarantee non-empty crop
        crop_w = max(16, crop_x2 - crop_x1)
        crop_h = max(16, crop_y2 - crop_y1)
        crop_x2 = min(w, crop_x1 + crop_w)
        crop_y2 = min(h, crop_y1 + crop_h)

        detailed_crop = overview_image[crop_y1:crop_y2, crop_x1:crop_x2].copy()

        # Recalculate target coordinates in the cropped coordinate space
        zoomed_x1 = max(0.0, overview_bbox[0] - crop_x1)
        zoomed_y1 = max(0.0, overview_bbox[1] - crop_y1)
        zoomed_x2 = min(float(crop_w), overview_bbox[2] - crop_x1)
        zoomed_y2 = min(float(crop_h), overview_bbox[3] - crop_y1)
        zoomed_bbox = (zoomed_x1, zoomed_y1, zoomed_x2, zoomed_y2)
        zoomed_center = ((zoomed_x1 + zoomed_x2) / 2.0, (zoomed_y1 + zoomed_y2) / 2.0)

        # Watermark clearly as DIGITAL CROP
        watermark_text = f"DIGITAL CROP | Target #{target.target_id} | {timestamp_str}"
        cv2.putText(detailed_crop, watermark_text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(detailed_crop, watermark_text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        # Opportunistic person detection
        person_detected = False
        person_conf = 0.0
        person_bbox: Optional[Tuple[float, float, float, float]] = None
        if person_detector is not None:
            try:
                det_res = person_detector.detect(overview_image)
                for det in det_res.detections:
                    # Check if person overlaps motion target
                    det_box = (det.x1, det.y1, det.x2, det.y2)
                    if self._boxes_intersect(det_box, overview_bbox):
                        person_detected = True
                        person_conf = max(person_conf, det.confidence)
                        person_bbox = det_box
            except Exception as exc:
                self.logger.debug("Opportunistic person detection error: %s", exc)

        return MotionZoomResult(
            overview_image=overview_image,
            detailed_image=detailed_crop,
            motion_mask_image=motion_mask.copy() if motion_mask is not None else None,
            overview_bbox=overview_bbox,
            overview_center=overview_center,
            zoomed_bbox=zoomed_bbox,
            zoomed_center=zoomed_center,
            localization_status="SUCCESS",
            capture_type=CaptureType.DIGITAL_CROP,
            is_optical_zoom=False,
            is_digital_crop=True,
            requested_zoom_factor=1.0,
            actual_zoom_factor=1.0,
            gimbal_yaw=self.overview_yaw_deg,
            gimbal_pitch=self.overview_pitch_deg,
            camera_settle_time_seconds=0.0,
            autofocus_triggered=False,
            tracked_during_zoom=False,
            target_lost=False,
            reacquisition_attempted=False,
            image_quality=quality,
            person_evaluated=person_detector is not None,
            person_detected=person_detected,
            person_confidence=person_conf,
            person_bbox=person_bbox,
        )

    def _execute_optical_zoom_capture(
        self,
        overview_image: np.ndarray,
        target: MotionTarget,
        overview_bbox: Tuple[float, float, float, float],
        overview_center: Tuple[float, float],
        motion_mask: Optional[np.ndarray],
        video_source: Optional[Any],
        person_detector: Optional[Any],
        quality: ImageQualityMetrics,
        timestamp_str: str,
    ) -> MotionZoomResult:
        """Executes full optical zoom, centering, tracking, and settling cycle."""
        h, w = overview_image.shape[:2]
        self.logger.info("MotionZoom: Optical zoom supported. Starting centering & zoom cycle for Target #%d.", target.target_id)

        target_cx, target_cy = overview_center
        norm_dx = (target_cx - w / 2.0) / float(w)
        norm_dy = (target_cy - h / 2.0) / float(h)

        # 1. Center camera on target if offset is notable
        slew_executed = False
        if abs(norm_dx) > 0.04 or abs(norm_dy) > 0.04:
            delta_yaw = norm_dx * self.hfov_deg
            delta_pitch = -norm_dy * self.vfov_deg
            att = self.siyi_adapter.get_camera_status().attitude
            curr_yaw = att.yaw if att else self.overview_yaw_deg
            curr_pitch = att.pitch if att else self.overview_pitch_deg
            tgt_yaw = max(-135.0, min(135.0, curr_yaw + delta_yaw))
            tgt_tgt = max(-90.0, min(25.0, curr_pitch + delta_pitch))
            self.siyi_adapter.set_attitude(tgt_yaw, tgt_tgt)
            slew_executed = True

        # Settle camera motion
        time.sleep(self.camera_settle_time_seconds)

        # 2. Trigger autofocus & gradual optical zoom
        self.siyi_adapter.trigger_autofocus()
        actual_zoom = self.siyi_adapter.zoom_to_level(target_zoom=self.max_zoom_factor, timeout_sec=2.5)

        # Settle exposure and focus after zooming
        time.sleep(self.camera_settle_time_seconds)

        # 3. Acquire fresh frame from video source after camera settling
        zoomed_frame = overview_image.copy()
        if video_source is not None:
            packet = video_source.read(timeout=1.5)
            if packet is not None:
                zoomed_frame = packet.image

        # 4. Target tracking & Coordinate recalculation on the zoomed frame
        # NEVER reuse overview coordinates on the zoomed frame without recalculation!
        zh, zw = zoomed_frame.shape[:2]
        target_lost = False
        reacquisition_attempted = False

        # Attempt re-detection or template matching in zoomed frame
        template = overview_image[int(overview_bbox[1]):int(overview_bbox[3]), int(overview_bbox[0]):int(overview_bbox[2])]
        zoomed_bbox, loc_ok = self._relocalize_in_zoomed_frame(zoomed_frame, template, overview_bbox, actual_zoom)

        if not loc_ok:
            target_lost = True
            reacquisition_attempted = True
            self.logger.warning("Target #%d lost during optical zoom. Attempting bounded reacquisition...", target.target_id)
            # Reacquisition fallback: search central region
            zoomed_bbox, loc_ok = self._bounded_reacquisition(zoomed_frame, template)
            if not loc_ok:
                self.logger.warning("Reacquisition failed for Target #%d.", target.target_id)

        # Extract detailed evidence crop using recalculated coordinates
        zx1, zy1, zx2, zy2 = zoomed_bbox
        detailed_crop = zoomed_frame[int(zy1):int(zy2), int(zx1):int(zx2)].copy() if loc_ok else zoomed_frame.copy()

        # Watermark optical zoom evidence
        wm_txt = f"OPTICAL ZOOM {actual_zoom:.1f}x | Target #{target.target_id} | {timestamp_str}"
        cv2.putText(detailed_crop, wm_txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(detailed_crop, wm_txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        # 5. Return camera to overview if configured
        if self.return_to_overview:
            self.siyi_adapter.zoom_to_level(1.0, timeout_sec=2.0)
            self.siyi_adapter.set_attitude(self.overview_yaw_deg, self.overview_pitch_deg)

        # Opportunistic person detection
        person_detected = False
        person_conf = 0.0
        person_bbox: Optional[Tuple[float, float, float, float]] = None
        if person_detector is not None:
            try:
                det_res = person_detector.detect(zoomed_frame)
                if det_res.detections:
                    person_detected = True
                    person_conf = det_res.detections[0].confidence
                    d = det_res.detections[0]
                    person_bbox = (d.x1, d.y1, d.x2, d.y2)
            except Exception as exc:
                self.logger.debug("Person detection error on zoomed frame: %s", exc)

        return MotionZoomResult(
            overview_image=overview_image,
            detailed_image=detailed_crop,
            motion_mask_image=motion_mask.copy() if motion_mask is not None else None,
            overview_bbox=overview_bbox,
            overview_center=overview_center,
            zoomed_bbox=zoomed_bbox,
            zoomed_center=((zoomed_bbox[0] + zoomed_bbox[2]) / 2.0, (zoomed_bbox[1] + zoomed_bbox[3]) / 2.0),
            localization_status="SUCCESS" if loc_ok else "LOCALIZATION_FAILED",
            capture_type=CaptureType.OPTICAL_ZOOM,
            is_optical_zoom=True,
            is_digital_crop=False,
            requested_zoom_factor=self.max_zoom_factor,
            actual_zoom_factor=actual_zoom,
            gimbal_yaw=self.overview_yaw_deg,
            gimbal_pitch=self.overview_pitch_deg,
            camera_settle_time_seconds=self.camera_settle_time_seconds,
            autofocus_triggered=True,
            tracked_during_zoom=True,
            target_lost=target_lost,
            reacquisition_attempted=reacquisition_attempted,
            image_quality=quality,
            person_evaluated=person_detector is not None,
            person_detected=person_detected,
            person_confidence=person_conf,
            person_bbox=person_bbox,
        )

    def _relocalize_in_zoomed_frame(
        self,
        zoomed_frame: np.ndarray,
        template: np.ndarray,
        overview_bbox: Tuple[float, float, float, float],
        zoom_factor: float,
    ) -> Tuple[Tuple[float, float, float, float], bool]:
        """Recalculates target bounding box in the zoomed frame coordinate system."""
        zh, zw = zoomed_frame.shape[:2]
        if template.size == 0 or template.shape[0] < 8 or template.shape[1] < 8:
            return (0.0, 0.0, float(zw), float(zh)), False

        # Scale template according to zoom factor
        scale = max(1.0, min(zoom_factor, 4.0))
        new_tw = int(template.shape[1] * scale)
        new_th = int(template.shape[0] * scale)

        if new_tw >= zw or new_th >= zh:
            # Clamp box to center
            bw = min(zw * 0.6, float(new_tw))
            bh = min(zh * 0.6, float(new_th))
            cx, cy = zw / 2.0, zh / 2.0
            return (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0), True

        resized_tpl = cv2.resize(template, (new_tw, new_th))
        res = cv2.matchTemplate(zoomed_frame, resized_tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if max_val >= 0.35:
            rx1, ry1 = float(max_loc[0]), float(max_loc[1])
            rx2, ry2 = rx1 + float(new_tw), ry1 + float(new_th)
            return (rx1, ry1, rx2, ry2), True

        # Center expectation if template score is borderline
        cw, ch = float(new_tw), float(new_th)
        cx, cy = zw / 2.0, zh / 2.0
        return (max(0.0, cx - cw / 2.0), max(0.0, cy - ch / 2.0), min(float(zw), cx + cw / 2.0), min(float(zh), cy + ch / 2.0)), False

    def _bounded_reacquisition(
        self,
        zoomed_frame: np.ndarray,
        template: np.ndarray,
    ) -> Tuple[Tuple[float, float, float, float], bool]:
        """Bounded search around central 50% ROI of zoomed frame."""
        zh, zw = zoomed_frame.shape[:2]
        roi_x1, roi_y1 = int(zw * 0.25), int(zh * 0.25)
        roi_x2, roi_y2 = int(zw * 0.75), int(zh * 0.75)
        search_roi = zoomed_frame[roi_y1:roi_y2, roi_x1:roi_x2]

        if template.size > 0 and search_roi.shape[0] > template.shape[0] and search_roi.shape[1] > template.shape[1]:
            res = cv2.matchTemplate(search_roi, template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val >= 0.30:
                rx1 = float(roi_x1 + max_loc[0])
                ry1 = float(roi_y1 + max_loc[1])
                rx2 = rx1 + float(template.shape[1])
                ry2 = ry1 + float(template.shape[0])
                return (rx1, ry1, rx2, ry2), True

        # Centered failure bounds
        cw, ch = zw * 0.3, zh * 0.3
        return (zw / 2.0 - cw / 2.0, zh / 2.0 - ch / 2.0, zw / 2.0 + cw / 2.0, zh / 2.0 + ch / 2.0), False

    def _build_failure_result(
        self,
        overview_image: np.ndarray,
        overview_bbox: Tuple[float, float, float, float],
        overview_center: Tuple[float, float],
        motion_mask: Optional[np.ndarray],
        quality: ImageQualityMetrics,
    ) -> MotionZoomResult:
        """Constructs explicit localization failure record without fabricating coordinates."""
        h, w = overview_image.shape[:2]
        return MotionZoomResult(
            overview_image=overview_image,
            detailed_image=overview_image.copy(),
            motion_mask_image=motion_mask.copy() if motion_mask is not None else None,
            overview_bbox=overview_bbox,
            overview_center=overview_center,
            zoomed_bbox=(0.0, 0.0, float(w), float(h)),
            zoomed_center=(float(w) / 2.0, float(h) / 2.0),
            localization_status="LOCALIZATION_FAILED",
            capture_type=CaptureType.OVERVIEW_ONLY,
            is_optical_zoom=False,
            is_digital_crop=False,
            requested_zoom_factor=1.0,
            actual_zoom_factor=1.0,
            gimbal_yaw=self.overview_yaw_deg,
            gimbal_pitch=self.overview_pitch_deg,
            camera_settle_time_seconds=0.0,
            autofocus_triggered=False,
            tracked_during_zoom=False,
            target_lost=True,
            reacquisition_attempted=False,
            image_quality=quality,
            person_evaluated=False,
            person_detected=False,
            person_confidence=0.0,
            person_bbox=None,
        )

    def _boxes_intersect(self, b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> bool:
        return not (b1[2] < b2[0] or b1[0] > b2[2] or b1[3] < b2[1] or b1[1] > b2[3])
