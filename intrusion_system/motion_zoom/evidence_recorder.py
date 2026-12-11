"""Atomic Evidence Storage and Rich Metadata Writer for Motion Zoom Events."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from intrusion_system.events.database import EventDatabase, EventRecord
from intrusion_system.events.retention import RetentionManager
from intrusion_system.motion_zoom.zoom_capture_controller import MotionZoomResult


class MotionEvidenceRecorder:
    """Safely and atomically writes motion event assets to timestamped disk directories."""

    def __init__(
        self,
        base_dir: str = "data/events/motion",
        database: Optional[EventDatabase] = None,
        retention_manager: Optional[RetentionManager] = None,
        camera_id: str = "jetson_surveillance_node_01",
        camera_model: str = "siyi_a8_mini",
        record_video_clips: bool = False,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.database = database
        self.retention = retention_manager
        self.camera_id = camera_id
        self.camera_model = camera_model
        self.record_video_clips = record_video_clips
        self.logger = logger or logging.getLogger(__name__)

        self.base_dir.mkdir(parents=True, exist_ok=True)

    def record_event(
        self,
        target_id: int,
        zoom_result: MotionZoomResult,
        all_motion_regions: Optional[List[Any]] = None,
        pre_event_frames: Optional[List[np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Atomically saves overview, crop, mask, and metadata in a unique folder. Never overwrites."""
        # 1. Enforce disk budget
        if self.retention is not None:
            self.retention.enforce_disk_budget()

        # 2. Generate unique timestamped directory
        now_dt = datetime.now(timezone.utc)
        date_folder = now_dt.strftime("%Y-%m-%d")
        time_slug = now_dt.strftime("%Y%m%d_%H%M%S")
        timestamp_utc = now_dt.isoformat()
        timestamp_local = datetime.now().isoformat()
        unix_ts = time.time()

        base_event_id = f"MOTION_{time_slug}_TRK{target_id}"
        event_dir = self.base_dir / date_folder / base_event_id

        # Collision prevention: never overwrite existing evidence
        counter = 1
        while event_dir.exists():
            event_id = f"{base_event_id}_{counter:02d}"
            event_dir = self.base_dir / date_folder / event_id
            counter += 1
        else:
            event_id = event_dir.name

        event_dir.mkdir(parents=True, exist_ok=True)
        saved_files: Dict[str, str] = {}

        # 3. Save Overview Image atomically
        overview_path = event_dir / "overview.jpg"
        if self._save_image_atomic(overview_path, zoom_result.overview_image):
            saved_files["overview"] = str(overview_path)

        # 4. Save Detailed Zoom / Digital Crop Image atomically
        crop_filename = "detailed_target.jpg"
        crop_path = event_dir / crop_filename
        if self._save_image_atomic(crop_path, zoom_result.detailed_image):
            saved_files["detailed_target"] = str(crop_path)

        # 5. Save Motion Mask Image (if available)
        if zoom_result.motion_mask_image is not None and zoom_result.motion_mask_image.size > 0:
            mask_path = event_dir / "motion_mask.jpg"
            if self._save_image_atomic(mask_path, zoom_result.motion_mask_image):
                saved_files["motion_mask"] = str(mask_path)

        # 6. Save optional video clip
        if self.record_video_clips and pre_event_frames and len(pre_event_frames) > 0:
            clip_path = event_dir / "before_event.mp4"
            if self._write_video_clip(clip_path, pre_event_frames):
                saved_files["before_event"] = str(clip_path)

        # 7. Construct complete, structured metadata.json
        meta: Dict[str, Any] = {
            "event_id": event_id,
            "event_type": "MOTION",
            "timestamps": {
                "utc": timestamp_utc,
                "local": timestamp_local,
                "unix": unix_ts,
            },
            "camera": {
                "camera_id": self.camera_id,
                "camera_model": self.camera_model,
                "control_status": "ONLINE" if zoom_result.is_optical_zoom or zoom_result.is_digital_crop else "OFFLINE",
                "optical_zoom_supported": zoom_result.is_optical_zoom,
                "digital_zoom_supported": zoom_result.is_digital_crop,
                "capture_type": zoom_result.capture_type.value,
                "requested_zoom_factor": zoom_result.requested_zoom_factor,
                "actual_zoom_factor": zoom_result.actual_zoom_factor,
                "gimbal_yaw": zoom_result.gimbal_yaw,
                "gimbal_pitch": zoom_result.gimbal_pitch,
            },
            "motion": {
                "target_id": target_id,
                "localization_status": zoom_result.localization_status,
                "overview_bbox": list(zoom_result.overview_bbox),
                "overview_center": list(zoom_result.overview_center),
                "all_motion_regions": [list(b) for b in (all_motion_regions or [])],
            },
            "zoomed_target": {
                "zoomed_bbox": list(zoom_result.zoomed_bbox),
                "zoomed_center": list(zoom_result.zoomed_center),
                "is_recalculated": True,
            },
            "camera_control": {
                "settle_time_seconds": zoom_result.camera_settle_time_seconds,
                "autofocus_triggered": zoom_result.autofocus_triggered,
                "movement_settled": True,
            },
            "tracking": {
                "tracked_during_zoom": zoom_result.tracked_during_zoom,
                "target_lost": zoom_result.target_lost,
                "reacquisition_attempted": zoom_result.reacquisition_attempted,
            },
            "image_quality": {
                "brightness": zoom_result.image_quality.brightness,
                "contrast": zoom_result.image_quality.contrast,
                "sharpness": zoom_result.image_quality.sharpness,
                "quality_state": getattr(zoom_result.image_quality, "quality_label", "GOOD"),
            },
            "person_detection": {
                "evaluated": zoom_result.person_evaluated,
                "person_detected": zoom_result.person_detected,
                "confidence": zoom_result.person_confidence,
                "person_bbox": list(zoom_result.person_bbox) if zoom_result.person_bbox else None,
            },
            "saved_files": saved_files,
        }

        # 8. Write metadata.json atomically
        meta_path = event_dir / "metadata.json"
        tmp_meta = event_dir / f".tmp_meta_{os.getpid()}_{int(time.time()*1000)}"
        try:
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            tmp_meta.replace(meta_path)
            saved_files["metadata"] = str(meta_path)
        except Exception as exc:
            self.logger.error("Failed writing metadata.json to %s: %s", meta_path, exc)
            if tmp_meta.exists():
                tmp_meta.unlink()

        # 9. Insert into database if available
        if self.database is not None:
            try:
                record = EventRecord(
                    event_id=event_id,
                    timestamp_utc=timestamp_utc,
                    timestamp_local=timestamp_local,
                    camera_id=self.camera_id,
                    camera_model=self.camera_model,
                    detection_class="person" if zoom_result.person_detected else "motion_unclassified",
                    confidence=zoom_result.person_confidence if zoom_result.person_detected else 1.0,
                    track_id=target_id,
                    motion_score=1.0,
                    duration_seconds=1.0,
                    zone_name="motion_sector",
                    zoom_factor=zoom_result.actual_zoom_factor,
                    gimbal_yaw=zoom_result.gimbal_yaw,
                    gimbal_pitch=zoom_result.gimbal_pitch,
                    brightness=zoom_result.image_quality.brightness,
                    contrast=zoom_result.image_quality.contrast,
                    sharpness=zoom_result.image_quality.sharpness,
                    evidence_dir=str(event_dir),
                    has_overview=True,
                    has_crop=True,
                    has_video="before_event" in saved_files,
                    status="MOTION_CAPTURED",
                )
                self.database.insert_event(record)
            except Exception as exc:
                self.logger.error("Failed recording motion event in database: %s", exc)

        self.logger.info("Motion Event captured successfully: %s -> %s", event_id, event_dir)
        return meta

    def _save_image_atomic(self, dest_path: Path, image: np.ndarray) -> bool:
        """Atomically saves an image using a temporary file and atomic filesystem replace."""
        if image is None or image.size == 0:
            return False
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest_path.parent / f".tmp_{dest_path.stem}_{os.getpid()}_{int(time.time()*1000)}.jpg"
        try:
            ok = cv2.imwrite(str(tmp), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok and tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dest_path)
                return True
            if tmp.exists():
                tmp.unlink()
            return False
        except Exception as exc:
            self.logger.error("Error saving image %s: %s", dest_path, exc)
            if tmp.exists():
                tmp.unlink()
            return False

    def _write_video_clip(self, dest_path: Path, frames: List[np.ndarray], fps: float = 25.0) -> bool:
        """Encodes frames to MP4 video atomically."""
        if not frames:
            return False
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames[0].shape[:2]
        tmp = dest_path.parent / f".tmp_{dest_path.stem}_{os.getpid()}_{int(time.time()*1000)}.mp4"
        try:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(tmp), fourcc, fps, (w, h))
            for f in frames:
                if f.shape[:2] != (h, w):
                    f = cv2.resize(f, (w, h))
                writer.write(f)
            writer.release()
            if tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dest_path)
                return True
            if tmp.exists():
                tmp.unlink()
            return False
        except Exception as exc:
            self.logger.error("Error writing video clip %s: %s", dest_path, exc)
            if tmp.exists():
                tmp.unlink()
            return False
