"""Central Event Manager coordinating event creation, duplicate suppression, and storage."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from pathlib import Path
import queue
import threading
import time
import math
import uuid
from typing import Any, Optional

import numpy as np

from intrusion_system.camera.camera_controller import CameraController
from intrusion_system.detection.temporal_confirmation import CandidateRecord
from intrusion_system.detection.zone_manager import ZoneEvent
from intrusion_system.events.database import EventDatabase, EventRecord
from intrusion_system.events.evidence_writer import CircularFrameBuffer, EvidenceWriter
from intrusion_system.events.retention import RetentionManager


class EventManager:
    """Orchestrates intrusion event creation, duplicate suppression, and evidence storage."""

    def __init__(
        self,
        database: EventDatabase,
        evidence_writer: EvidenceWriter,
        retention_manager: RetentionManager,
        camera_id: str = "node_01",
        camera_model: str = "siyi_a8_mini",
        cooldown_seconds: float = 5.0,
        pre_event_seconds: float = 3.0,
        post_event_seconds: float = 5.0,
        fps: float = 25.0,
        logger: Optional[logging.Logger] = None,
        max_buffer_bytes: int = 128 * 1024 * 1024,
        max_post_bytes: int = 128 * 1024 * 1024,
        max_active_recordings: int = 4,
        async_persistence: bool = False,
    ) -> None:
        self.database = database
        self.evidence_writer = evidence_writer
        self.retention = retention_manager
        self.camera_id = camera_id
        self.camera_model = camera_model
        self.cooldown_seconds = cooldown_seconds
        self.post_event_seconds = post_event_seconds
        self.fps = fps
        self.logger = logger or logging.getLogger(__name__)

        self.circular_buffer = CircularFrameBuffer(
            max_seconds=pre_event_seconds if evidence_writer.record_video_clips else 0,
            fps=fps, max_bytes=max_buffer_bytes)
        self.max_post_bytes = max_post_bytes
        self.max_active_recordings = max_active_recordings
        self.async_persistence = bool(async_persistence)
        self._last_frame_timestamp = None
        self._last_event_times: dict[str, float] = {}  # key -> timestamp
        self._active_post_recordings: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._storage_critical = False
        self._retention_pending = False
        self._persist_queue: Optional[queue.Queue] = None
        self._persist_thread: Optional[threading.Thread] = None
        if self.async_persistence:
            self._persist_queue = queue.Queue(maxsize=64)
            self._persist_thread = threading.Thread(
                target=self._persist_worker,
                name="EventPersistWorker",
                daemon=True,
            )
            self._persist_thread.start()

    def buffer_frame(self, timestamp: float, frame: np.ndarray) -> None:
        """Use source timestamps for clips, with a global memory and frame budget."""
        if self.evidence_writer.record_video_clips:
            self.circular_buffer.append(timestamp, frame)
        self._last_frame_timestamp = timestamp
        with self._lock:
            active_copy = list(self._active_post_recordings)
        for rec in active_copy:
            with self._lock:
                if rec not in self._active_post_recordings:
                    continue
                used = sum(r["bytes"] for r in self._active_post_recordings)
            if used + frame.nbytes > self.max_post_bytes:
                self._finish_recording(rec, "Post-event memory budget reached")
                continue
            if timestamp < rec["last_timestamp"]:
                self._finish_recording(rec, "Source timestamp moved backwards")
                continue
            if timestamp > rec["last_timestamp"]:
                rec["frames"].append(frame.copy())
                rec["bytes"] += frame.nbytes
                rec["last_timestamp"] = timestamp
            if timestamp >= rec["end_time"]:
                self._finish_recording(rec)
            elif len(rec["frames"]) >= rec["max_frames"]:
                self._finish_recording(rec, "Post-event frame budget reached")

    def _finalize_post_recording_io(self, record: EventRecord, saved: dict[str, str], frames: list[np.ndarray], reason: Optional[str]) -> None:
        dest = Path(record.evidence_dir) / "after_event.mp4"
        success = self.evidence_writer._write_video_clip(dest, frames)
        if success:
            saved["after_event"] = str(dest)
            record.has_video = True
        record.status = "EVIDENCE_CAPTURED" if success and reason is None else "PARTIAL_EVIDENCE"
        record.error_message = reason if success else "Post-event video encoding failed"
        if not self.evidence_writer.save_metadata(record, saved):
            record.status = "EVIDENCE_FAILED"
            record.error_message = "Final metadata write failed"
        if not self.database.update_status(record.event_id, record.status, record.error_message,
                                           has_video=record.has_video):
            self.logger.error("Could not finalize database record %s", record.event_id)

    def _finish_recording(self, rec, reason=None):
        with self._lock:
            if rec in self._active_post_recordings:
                self._active_post_recordings.remove(rec)
        if self.async_persistence and self._persist_queue is not None:
            try:
                self._persist_queue.put_nowait(("finish_recording", rec["record"], rec["saved_files"], rec["frames"], reason))
                return
            except queue.Full:
                self.logger.warning("Persistence queue full; finalizing post-recording synchronously.")
        self._finalize_post_recording_io(rec["record"], rec["saved_files"], rec["frames"], reason)

    def _persist_worker(self) -> None:
        while True:
            item = self._persist_queue.get()
            try:
                if item is None:
                    return
                op = item[0]
                if op == "trigger":
                    _, record, overview_img, crop_img, pre_frames, threat_cat, cls_name, cooldown_key = item
                    self._execute_trigger_persist(record, overview_img, crop_img, pre_frames, threat_cat, cls_name, cooldown_key)
                elif op == "finish_recording":
                    _, record, saved, frames, reason = item
                    self._finalize_post_recording_io(record, saved, frames, reason)
                elif op == "prune_expired":
                    self._retention_pending = False
                    self.retention.prune_expired_events()
                    self._storage_critical = self.retention.check_storage().is_critical
            except Exception as exc:
                self.logger.error("Background event persistence error: %s", exc, exc_info=True)
            finally:
                self._persist_queue.task_done()

    def _execute_trigger_persist(
        self,
        record: EventRecord,
        overview_img: np.ndarray,
        crop_img: np.ndarray,
        pre_frames: list[np.ndarray],
        threat_cat: str,
        cls_name: str,
        cooldown_key: str,
    ) -> bool:
        if not self.retention.enforce_disk_budget():
            self._storage_critical = True
            self.logger.error("Capture deferred: storage remains critical")
            with self._lock:
                self._last_event_times.pop(cooldown_key, None)
            return False
        self._storage_critical = False
        try:
            saved_media = self.evidence_writer.save_event_evidence(
                event_record=record,
                overview_image=overview_img,
                zoomed_or_crop_image=crop_img,
                pre_event_frames=pre_frames,
                threat_category=threat_cat,
                class_name=cls_name,
                publish_gallery=False,
            )
        except (OSError, ValueError) as exc:
            record.status = "EVIDENCE_FAILED"
            record.error_message = str(exc)
            self.database.insert_event(record)
            self.logger.error("Evidence write failed: %s", exc)
            with self._lock:
                self._last_event_times.pop(cooldown_key, None)
            return False

        if not self.database.insert_event(record):
            record.status = "DATABASE_FAILED"
            record.error_message = "Database insert failed; capture remains unacknowledged"
            self.evidence_writer.save_metadata(record, saved_media)
            with self._lock:
                self._last_event_times.pop(cooldown_key, None)
            return False
        if record.status == "EVIDENCE_FAILED" or not {"overview", "detected_person", "metadata"}.issubset(saved_media):
            with self._lock:
                self._last_event_times.pop(cooldown_key, None)
            return False

        self.evidence_writer.publish_event_gallery(record, overview_img, crop_img, threat_cat, cls_name)
        self.logger.info("Intrusion event persisted: %s (Zone: %s)", record.event_id, record.zone_name)
        return True

    def trigger_retention_prune_async(self) -> None:
        if self.async_persistence and self._persist_queue is not None:
            if self._retention_pending:
                return
            self._retention_pending = True
            try:
                self._persist_queue.put_nowait(("prune_expired",))
            except queue.Full:
                self._retention_pending = False
        else:
            self.retention.prune_expired_events()

    def close(self) -> None:
        """Flush available frames and drain async persistence queue cleanly."""
        with self._lock:
            pending_recs = list(self._active_post_recordings)
        for rec in pending_recs:
            self._finish_recording(rec, "Shutdown before post-event window completed")
        if self._persist_thread is not None and self._persist_queue is not None:
            self._persist_queue.put(None)
            if self._persist_thread.is_alive():
                self._persist_thread.join(timeout=15.0)
            self._persist_thread = None
        if hasattr(self.evidence_writer, "close"):
            self.evidence_writer.close()
        self.circular_buffer.clear()

    def trigger_intrusion_event(
        self,
        candidate: CandidateRecord,
        zone_event: Optional[ZoneEvent],
        current_frame: np.ndarray,
        camera_controller: Optional[CameraController] = None,
        image_metrics: Optional[dict[str, float]] = None,
        motion_score: float = 0.0,
    ) -> Optional[str]:
        """Validates cooldown and records a confirmed intrusion event."""
        now = self._last_frame_timestamp if self._last_frame_timestamp is not None else candidate.last_detected_time
        zone_name = zone_event.zone_name if zone_event else "general_scene"
        cooldown_key = f"{candidate.track_id}_{zone_name}"

        # Cooldown check
        with self._lock:
            if cooldown_key in self._last_event_times:
                if now - self._last_event_times[cooldown_key] < self.cooldown_seconds:
                    self.logger.debug("Suppressing duplicate event for %s (cooldown active)", cooldown_key)
                    return None
            if self.async_persistence and self._storage_critical:
                if not self.retention.enforce_disk_budget():
                    self.logger.error("Capture deferred: storage remains critical")
                    return None
                self._storage_critical = False

        if not self.async_persistence:
            if not self.retention.enforce_disk_budget():
                self.logger.error("Capture deferred: storage remains critical")
                return None

        # Generate unique event identifier
        utc_dt = datetime.now(timezone.utc)
        utc_str = utc_dt.isoformat()
        local_str = datetime.now().isoformat()
        timestamp_slug = utc_dt.strftime("%Y%m%d_%H%M%S")
        event_id = f"EVT_{timestamp_slug}_TRK{candidate.track_id}_{uuid.uuid4().hex[:12]}"

        metrics = image_metrics or {"brightness": 120.0, "contrast": 50.0, "sharpness": 100.0}

        # Coordinate evidence capture via CameraController
        overview_img = current_frame.copy()
        crop_img = current_frame.copy()
        zoom_factor = 1.0
        gimbal_yaw = 0.0
        gimbal_pitch = -15.0

        if camera_controller is not None:
            zoom_res = camera_controller.capture_evidence(
                current_frame=current_frame,
                target_bbox=candidate.latest_bbox,
                target_id=candidate.track_id,
                confidence=candidate.max_confidence,
                timestamp_str=local_str,
                threat_category=getattr(candidate, "threat_category", "human"),
                class_name=getattr(candidate, "class_name", "person"),
            )
            overview_img = zoom_res.overview_image
            crop_img = zoom_res.zoomed_or_cropped_image
            zoom_factor = zoom_res.zoom_factor
            gimbal_yaw = zoom_res.gimbal_yaw
            gimbal_pitch = zoom_res.gimbal_pitch

        date_str = utc_str[:10]
        event_dir = self.evidence_writer.base_dir / date_str / event_id

        record = EventRecord(
            event_id=event_id,
            timestamp_utc=utc_str,
            timestamp_local=local_str,
            camera_id=self.camera_id,
            camera_model=self.camera_model,
            detection_class=getattr(candidate, "class_name", "person"),
            confidence=candidate.max_confidence,
            track_id=candidate.track_id,
            motion_score=motion_score,
            duration_seconds=candidate.duration_seconds,
            zone_name=zone_name,
            zoom_factor=zoom_factor,
            gimbal_yaw=gimbal_yaw,
            gimbal_pitch=gimbal_pitch,
            brightness=metrics.get("brightness", 120.0),
            contrast=metrics.get("contrast", 50.0),
            sharpness=metrics.get("sharpness", 100.0),
            evidence_dir=str(event_dir),
            has_overview=True,
            has_crop=True,
            has_video=False,
            status="CONFIRMED",
        )

        # Pull pre-event frames
        pre_frames = [f[1] for f in self.circular_buffer.get_frames()]

        wants_post = self.evidence_writer.record_video_clips and self.post_event_seconds > 0
        with self._lock:
            used_bytes = sum(r["bytes"] for r in self._active_post_recordings)
            can_record = (len(self._active_post_recordings) < self.max_active_recordings
                          and used_bytes + current_frame.nbytes <= self.max_post_bytes)
        record.status = "RECORDING" if wants_post and can_record else "EVIDENCE_CAPTURED"
        if wants_post and not can_record:
            record.status = "PARTIAL_EVIDENCE"
            record.error_message = "Post-event recording budget reached"

        threat_cat = getattr(candidate, "threat_category", "human")
        cls_name = getattr(candidate, "class_name", "person")

        if self.async_persistence and self._persist_queue is not None:
            saved_media: dict[str, str] = {"overview": str(event_dir / "overview.jpg"), "detected_person": str(event_dir / "detected_person.jpg"), "metadata": str(event_dir / "metadata.json")}
            with self._lock:
                self._last_event_times = {key: value for key, value in self._last_event_times.items()
                                          if 0 <= now - value < self.cooldown_seconds}
                self._last_event_times[cooldown_key] = now
            try:
                self._persist_queue.put_nowait((
                    "trigger", record, overview_img, crop_img, pre_frames,
                    threat_cat, cls_name, cooldown_key,
                ))
            except queue.Full:
                with self._lock:
                    self._last_event_times.pop(cooldown_key, None)
                self.logger.warning("Persistence queue full; dropping event %s.", event_id)
                return None
            if wants_post and can_record:
                with self._lock:
                    self._active_post_recordings.append({
                        "record": record, "saved_files": saved_media,
                        "end_time": now + self.post_event_seconds, "last_timestamp": now,
                        "frames": [current_frame.copy()], "bytes": current_frame.nbytes,
                        "max_frames": max(2, math.ceil(self.post_event_seconds * self.fps) + 1),
                    })
            return event_id

        # Synchronous path (used by direct unit tests)
        try:
            saved_media = self.evidence_writer.save_event_evidence(
                event_record=record,
                overview_image=overview_img,
                zoomed_or_crop_image=crop_img,
                pre_event_frames=pre_frames,
                threat_category=threat_cat,
                class_name=cls_name,
                publish_gallery=False,
            )
        except (OSError, ValueError) as exc:
            record.status = "EVIDENCE_FAILED"
            record.error_message = str(exc)
            self.database.insert_event(record)
            self.logger.error("Evidence write failed: %s", exc)
            return None

        if not self.database.insert_event(record):
            record.status = "DATABASE_FAILED"
            record.error_message = "Database insert failed; capture remains unacknowledged"
            self.evidence_writer.save_metadata(record, saved_media)
            return None
        if record.status == "EVIDENCE_FAILED" or not {"overview", "detected_person", "metadata"}.issubset(saved_media):
            return None

        with self._lock:
            self._last_event_times = {key: value for key, value in self._last_event_times.items()
                                      if 0 <= now - value < self.cooldown_seconds}
            self._last_event_times[cooldown_key] = now
        self.evidence_writer.publish_event_gallery(record, overview_img, crop_img, threat_cat, cls_name)
        self.logger.info("Intrusion event persisted: %s (Zone: %s)", event_id, zone_name)
        if wants_post and can_record:
            with self._lock:
                self._active_post_recordings.append({
                    "record": record, "saved_files": saved_media,
                    "end_time": now + self.post_event_seconds, "last_timestamp": now,
                    "frames": [current_frame.copy()], "bytes": current_frame.nbytes,
                    "max_frames": max(2, math.ceil(self.post_event_seconds * self.fps) + 1),
                })
        return event_id
