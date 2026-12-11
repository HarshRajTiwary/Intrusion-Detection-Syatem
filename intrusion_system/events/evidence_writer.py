"""Evidence writer: atomic writes of images, circular pre/post video buffering, and structured metadata."""

from __future__ import annotations

import collections
import csv
from dataclasses import asdict
from datetime import datetime
import json
import html
import re
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time
import threading
import uuid
from typing import Any, Optional

import cv2
import numpy as np

from intrusion_system.events.database import EventRecord
from intrusion_system.events.storage import atomic_json, event_path
from intrusion_system.monitoring.system_info import build_standalone_info


class CircularFrameBuffer:
    """Thread-safe bounded ring buffer retaining pre-event video frames."""

    def __init__(self, max_seconds: float = 3.0, fps: float = 25.0,
                 max_bytes: int = 128 * 1024 * 1024) -> None:
        self.capacity = max(0, int(max_seconds * fps))
        self.max_seconds = max_seconds
        self.max_bytes = max_bytes
        self._buffer = collections.deque()
        self._bytes = 0
        self._lock = threading.Lock()

    def append(self, timestamp: float, frame: np.ndarray) -> None:
        with self._lock:
            if self._buffer and timestamp < self._buffer[-1][0]:
                self._buffer.clear()
                self._bytes = 0
            while self._buffer and timestamp - self._buffer[0][0] > self.max_seconds:
                self._bytes -= self._buffer.popleft()[1].nbytes
            if self.capacity == 0 or frame.nbytes > self.max_bytes:
                return
            self._buffer.append((timestamp, frame.copy()))
            self._bytes += frame.nbytes
            while (len(self._buffer) > self.capacity or self._bytes > self.max_bytes
                   or timestamp - self._buffer[0][0] > self.max_seconds):
                self._bytes -= self._buffer.popleft()[1].nbytes

    def get_frames(self) -> list[tuple[float, np.ndarray]]:
        with self._lock:
            return list(self._buffer)

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._bytes = 0


class EvidenceWriter:
    """Writes event artifacts atomically to disk with directory structure isolation and saves to detected_intruder/."""

    def __init__(
        self,
        base_dir: str | Path = "data/events",
        record_video_clips: bool = True,
        video_fourcc: str = "mp4v",
        video_fps: float = 25.0,
        detected_intruder_dir: str | Path = "detected_intruder",
        cloud_sync_enabled: bool = False,
        logger: Optional[logging.Logger] = None,
        async_dashboard_refresh: bool = False,
        dashboard_debounce_seconds: float = 1.5,
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.detected_intruder_dir = Path(detected_intruder_dir).resolve()
        self.detected_intruder_dir.mkdir(parents=True, exist_ok=True)
        self.record_video_clips = record_video_clips
        self.video_fourcc = video_fourcc
        self.video_fps = video_fps
        self.cloud_sync_enabled = cloud_sync_enabled
        self.logger = logger or logging.getLogger(__name__)
        self.system_info_provider: Optional[Any] = None
        self.async_dashboard_refresh = bool(async_dashboard_refresh)
        self.dashboard_debounce_seconds = max(0.0, float(dashboard_debounce_seconds))
        self._gallery_lock = threading.RLock()
        self._batch_depth = 0
        self._batch_fields: Optional[list[str]] = None
        self._batch_rows: Optional[list[dict[str, str]]] = None
        self._batch_dirty = False
        self._dashboard_dirty = False
        self._dashboard_stop = threading.Event()
        self._dashboard_event = threading.Event()
        self._dashboard_thread: Optional[threading.Thread] = None
        self._last_dashboard_write = 0.0

    def _atomic_save_image(self, dest_path: Path, image: np.ndarray) -> bool:
        """Saves an image by first writing to a temporary file and atomically renaming."""
        # Ensure temporary filename preserves the file extension for OpenCV codec selection
        temp_file = dest_path.parent / f".tmp_{dest_path.stem}_{os.getpid()}_{uuid.uuid4().hex}{dest_path.suffix}"
        try:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            success = cv2.imwrite(str(temp_file), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if (not success) or (not temp_file.exists()):
                # Fallback to Pillow
                from PIL import Image
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                pil_img.save(str(temp_file), format="JPEG", quality=95)
                success = True

            if temp_file.exists():
                temp_file.replace(dest_path)
                return True
            return False
        except Exception as exc:
            self.logger.error("Failed saving image atomically to %s: %s", dest_path, exc)
            try:
                temp_file.unlink(missing_ok=True)
            except OSError:
                self.logger.warning("Could not remove temporary image %s", temp_file)
            return False

    def _write_video_clip(self, dest_path: Path, frames: list[np.ndarray]) -> bool:
        """Encode a clip and release its handle on every exit path."""
        if not frames:
            return False
        temp = dest_path.with_name(f".tmp_{uuid.uuid4().hex}{dest_path.suffix}")
        writer = None
        try:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frames[0].shape[:2]
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*self.video_fourcc),
                                     self.video_fps, (w, h))
            if not writer.isOpened():
                raise OSError("Video encoder could not open")
            for frame in frames:
                writer.write(cv2.resize(frame, (w, h)) if frame.shape[:2] != (h, w) else frame)
            writer.release()
            writer = None
            if not temp.exists() or temp.stat().st_size == 0:
                raise OSError("Video encoder produced no data")
            temp.replace(dest_path)
            return True
        except Exception as exc:
            self.logger.error("Failed encoding video to %s: %s", dest_path, exc)
            return False
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    self.logger.exception("Video encoder release failed")
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                self.logger.warning("Could not remove temporary clip %s", temp)

    def save_metadata(self, record: EventRecord, saved_files: dict[str, str]) -> bool:
        try:
            directory = event_path(self.base_dir, Path(record.evidence_dir), record.event_id)
            atomic_json(directory / "metadata.json", dict(asdict(record), saved_files=dict(saved_files)))
            return True
        except (OSError, ValueError) as exc:
            self.logger.error("Metadata write failed for %s: %s", record.event_id, exc)
            return False

    def create_event_directory(self, date_str: str, event_id: str) -> Path:
        """Builds path: base_dir/YYYY-MM-DD/EVENT_ID/."""
        event_dir = event_path(self.base_dir, self.base_dir / date_str / event_id, event_id)
        event_dir.mkdir(parents=True, exist_ok=False)
        return event_dir

    def save_event_evidence(
        self,
        event_record: EventRecord,
        overview_image: np.ndarray,
        zoomed_or_crop_image: np.ndarray,
        pre_event_frames: Optional[list[np.ndarray]] = None,
        post_event_frames: Optional[list[np.ndarray]] = None,
        threat_category: Optional[str] = None,
        class_name: Optional[str] = None,
        publish_gallery: bool = True,
    ) -> dict[str, str]:
        """Atomically saves all event media and metadata to disk, and duplicates to detected_intruder/."""
        date_str = event_record.timestamp_utc[:10]  # YYYY-MM-DD
        event_dir = self.create_event_directory(date_str, event_record.event_id)
        saved_files: dict[str, str] = {}

        # 1. Overview Image
        overview_path = event_dir / "overview.jpg"
        if self._atomic_save_image(overview_path, overview_image):
            saved_files["overview"] = str(overview_path)

        # 2. Detailed Crop / Zoomed Evidence Image
        crop_path = event_dir / "detected_person.jpg"
        if self._atomic_save_image(crop_path, zoomed_or_crop_image):
            saved_files["detected_person"] = str(crop_path)

        if event_record.zoom_factor > 1.0:
            zoomed_path = event_dir / "zoomed_evidence.jpg"
            if self._atomic_save_image(zoomed_path, zoomed_or_crop_image):
                saved_files["zoomed_evidence"] = str(zoomed_path)

        # 3. Video clips if enabled
        if self.record_video_clips:
            if pre_event_frames and len(pre_event_frames) > 0:
                pre_path = event_dir / "before_event.mp4"
                if self._write_video_clip(pre_path, pre_event_frames):
                    saved_files["before_event"] = str(pre_path)
                    event_record.has_video = True

            if post_event_frames and len(post_event_frames) > 0:
                post_path = event_dir / "after_event.mp4"
                if self._write_video_clip(post_path, post_event_frames):
                    saved_files["after_event"] = str(post_path)
                    event_record.has_video = True

        event_record.has_overview = "overview" in saved_files
        event_record.has_crop = "detected_person" in saved_files
        failures = []
        if not event_record.has_overview:
            failures.append("overview image")
        if not event_record.has_crop:
            failures.append("target crop")
        if self.record_video_clips and pre_event_frames and "before_event" not in saved_files:
            failures.append("pre-event video")
        if self.record_video_clips and post_event_frames and "after_event" not in saved_files:
            failures.append("post-event video")
        if failures:
            event_record.status = "EVIDENCE_FAILED"
            event_record.error_message = "Failed to save: " + ", ".join(failures)
        if self.save_metadata(event_record, saved_files):
            saved_files["metadata"] = str(event_dir / "metadata.json")
        else:
            event_record.status = "EVIDENCE_FAILED"
            event_record.error_message = "Metadata write failed"
        if publish_gallery and event_record.status != "EVIDENCE_FAILED":
            self.publish_event_gallery(event_record, overview_image, zoomed_or_crop_image,
                                       threat_category, class_name)

        if getattr(self, "cloud_sync_enabled", False):
            try:
                from intrusion_system.events.cloud_uploader import get_cloud_uploader
                uploader = get_cloud_uploader(logger=self.logger)
                for key, filepath in saved_files.items():
                    if filepath and Path(filepath).exists():
                        rel = Path(filepath).name
                        uploader.enqueue_file(filepath, f"data/events/{event_record.event_id}/{rel}")
            except Exception as c_err:
                self.logger.warning("Cloud upload enqueue failed for event evidence: %s", c_err)

        return saved_files

    def publish_event_gallery(self, event_record, overview_image, zoomed_or_crop_image,
                              threat_category=None, class_name=None):
        saved_files = {}
        # 5. Save to dedicated detected_intruder/ directory with crop and overview
        try:
            cat = self._filename_label(threat_category or "threat")
            cls = self._filename_label(class_name or event_record.detection_class or "target")
            time_slug = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
            conf_int = int(event_record.confidence * 100)

            crop_filename = f"CROP_{time_slug}_{cat}_{cls}_trk{event_record.track_id}_conf{conf_int}.jpg"
            overview_filename = f"OVERVIEW_{time_slug}_{cat}_{cls}_trk{event_record.track_id}.jpg"

            crop_dest = self.detected_intruder_dir / crop_filename
            overview_dest = self.detected_intruder_dir / overview_filename

            if self._atomic_save_image(crop_dest, zoomed_or_crop_image):
                saved_files["intruder_crop"] = str(crop_dest)
            if self._atomic_save_image(overview_dest, overview_image):
                saved_files["intruder_overview"] = str(overview_dest)

            # Auto date-wise organization
            try:
                date_str = datetime.now().strftime("%Y-%m-%d")
                date_folder = self.detected_intruder_dir / date_str
                date_folder.mkdir(parents=True, exist_ok=True)
                for src, fname in [(crop_dest, crop_filename), (overview_dest, overview_filename)]:
                    dest_p = date_folder / fname
                    if not dest_p.exists() and src.exists():
                        try:
                            os.link(src, dest_p)
                        except Exception:
                            shutil.copy2(src, dest_p)
            except Exception as d_err:
                self.logger.warning("Could not link into date folder: %s", d_err)

            if not {"intruder_crop", "intruder_overview"}.issubset(saved_files):
                raise OSError("Gallery image write failed")
            with self._gallery_lock:
                self._append_to_log(
                    timestamp=event_record.timestamp_local,
                    event_id=event_record.event_id,
                    threat_category=cat,
                    class_name=cls,
                    confidence=event_record.confidence,
                    track_id=event_record.track_id,
                    zone=event_record.zone_name,
                    crop_filename=crop_filename,
                    overview_filename=overview_filename,
                )
                self._update_dashboard_html()

            # Upload to Google Drive while keeping local gallery copy for dashboard until retention prunes it
            if getattr(self, "cloud_sync_enabled", False):
                try:
                    from intrusion_system.events.cloud_uploader import get_cloud_uploader
                    uploader = get_cloud_uploader(logger=self.logger)
                    uploader.enqueue_file(crop_dest, f"detected_intruder/{date_str}/{crop_filename}", delete_local=False)
                    uploader.enqueue_file(overview_dest, f"detected_intruder/{date_str}/{overview_filename}", delete_local=False)
                except Exception as c_err:
                    self.logger.warning("Cloud upload enqueue failed: %s", c_err)
        except Exception as exc:
            self.logger.error("Failed saving evidence copy to detected_intruder: %s", exc)

        return saved_files

    def save_instant_capture(
        self,
        frame: np.ndarray,
        bbox: Optional[tuple[float, float, float, float]] = None,
        threat_category: str = "movement",
        class_name: str = "target",
        confidence: float = 1.0,
        track_id: int = 0,
        zone: str = "general_scene",
    ) -> tuple[str, str]:
        """Directly captures and crops any movement screenshot into detected_intruder/."""
        h, w = frame.shape[:2]
        time_slug = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:8]
        local_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cat = self._filename_label(threat_category)
        cls = self._filename_label(class_name)
        conf_int = int(confidence * 100)
        event_id = f"SNAP_{time_slug}_TRK{track_id}"

        # Crop target from frame
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            pad_x = (x2 - x1) * 0.2
            pad_y = (y2 - y1) * 0.2
            cx1 = int(max(0, x1 - pad_x))
            cy1 = int(max(0, y1 - pad_y))
            cx2 = int(min(w, x2 + pad_x))
            cy2 = int(min(h, y2 + pad_y))
            crop_img = frame[cy1:cy2, cx1:cx2].copy()
            if crop_img.size == 0:
                crop_img = frame.copy()
        else:
            # Center 60% crop
            cx1 = int(w * 0.2)
            cy1 = int(h * 0.2)
            cx2 = int(w * 0.8)
            cy2 = int(h * 0.8)
            crop_img = frame[cy1:cy2, cx1:cx2].copy()

        crop_filename = f"CROP_{time_slug}_{cat}_{cls}_trk{track_id}_conf{conf_int}.jpg"
        overview_filename = f"OVERVIEW_{time_slug}_{cat}_{cls}_trk{track_id}.jpg"

        crop_dest = self.detected_intruder_dir / crop_filename
        overview_dest = self.detected_intruder_dir / overview_filename

        if not self._atomic_save_image(crop_dest, crop_img):
            raise OSError("Snapshot crop could not be saved")
        if not self._atomic_save_image(overview_dest, frame):
            raise OSError("Snapshot overview could not be saved")

        # Auto date-wise organization
        try:
            date_str = datetime.now().strftime("%Y-%m-%d")
            date_folder = self.detected_intruder_dir / date_str
            date_folder.mkdir(parents=True, exist_ok=True)
            for src, fname in [(crop_dest, crop_filename), (overview_dest, overview_filename)]:
                dest_p = date_folder / fname
                if not dest_p.exists() and src.exists():
                    try:
                        os.link(src, dest_p)
                    except Exception:
                        shutil.copy2(src, dest_p)
        except Exception as d_err:
            self.logger.warning("Could not link into date folder: %s", d_err)

        with self._gallery_lock:
            self._append_to_log(
                timestamp=local_ts,
                event_id=event_id,
                threat_category=cat,
                class_name=cls,
                confidence=confidence,
                track_id=track_id,
                zone=zone,
                crop_filename=crop_filename,
                overview_filename=overview_filename,
            )
            self._update_dashboard_html()

        # Upload to Google Drive while keeping local gallery copy for dashboard until retention prunes it
        if getattr(self, "cloud_sync_enabled", False):
            try:
                from intrusion_system.events.cloud_uploader import get_cloud_uploader
                uploader = get_cloud_uploader(logger=self.logger)
                uploader.enqueue_file(crop_dest, f"detected_intruder/{date_str}/{crop_filename}", delete_local=False)
                uploader.enqueue_file(overview_dest, f"detected_intruder/{date_str}/{overview_filename}", delete_local=False)
            except Exception as c_err:
                self.logger.warning("Cloud upload enqueue failed in instant capture: %s", c_err)

        return str(crop_dest), str(overview_dest)

    @staticmethod
    def _filename_label(value):
        return re.sub(r"[^a-z0-9_-]+", "_", str(value).lower())[:64] or "target"

    def _unlink_gallery_row_images(self, row: dict[str, str]) -> None:
        for key in ("Crop_Image", "Overview_Image"):
            name = row.get(key, "")
            if not re.fullmatch(r"(?:CROP|OVERVIEW)_[A-Za-z0-9_-]+\.jpg", name):
                raise ValueError("Unsafe gallery image name")
            path = self.detected_intruder_dir / name
            if path.is_symlink() or path.resolve().parent != self.detected_intruder_dir:
                raise ValueError("Linked gallery image")
            path.unlink(missing_ok=True)
            m_date = re.match(r"^(?:CROP|OVERVIEW)_(\d{4})(\d{2})(\d{2})_", name)
            if m_date:
                date_dir = self.detected_intruder_dir / f"{m_date.group(1)}-{m_date.group(2)}-{m_date.group(3)}"
                dated_path = date_dir / name
                if dated_path.exists() and not dated_path.is_symlink() and dated_path.resolve().parent == date_dir.resolve():
                    dated_path.unlink(missing_ok=True)

    def _rewrite_csv_atomic(self, log_file: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
        temporary = log_file.with_name(f".tmp_log_{uuid.uuid4().hex}.csv")
        try:
            with temporary.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(log_file)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                self.logger.warning("Could not remove temporary gallery log %s", temporary)

    def begin_gallery_batch(self) -> None:
        """Coalesces multiple CSV prunes and HTML rebuilds into a single atomic write."""
        with self._gallery_lock:
            self._batch_depth += 1

    def end_gallery_batch(self) -> None:
        """Flushes pending batched CSV deletions and dashboard HTML refresh."""
        with self._gallery_lock:
            if self._batch_depth <= 0:
                return
            self._batch_depth -= 1
            if self._batch_depth > 0:
                return
            log_file = self.detected_intruder_dir / "intruder_log.csv"
            dirty_csv = self._batch_dirty
            dirty_dash = self._dashboard_dirty
            rows = self._batch_rows
            fields = self._batch_fields
            self._batch_rows = None
            self._batch_fields = None
            self._batch_dirty = False
            if dirty_csv and rows is not None and fields is not None and log_file.exists():
                try:
                    self._rewrite_csv_atomic(log_file, fields, rows)
                except OSError as exc:
                    self.logger.error("Failed flushing batched gallery CSV: %s", exc)
            if dirty_dash:
                self._dashboard_dirty = False
                self._update_dashboard_html()

    def prune_gallery_event(self, event_id: str) -> bool:
        """Remove DB-linked gallery copies; independent manual snapshots are retained."""
        log_file = self.detected_intruder_dir / "intruder_log.csv"
        with self._gallery_lock:
            try:
                if self._batch_depth > 0:
                    if not log_file.exists():
                        return True
                    if self._batch_rows is None:
                        with log_file.open(newline="", encoding="utf-8", errors="replace") as stream:
                            sanitized_stream = (line.replace("\0", "") for line in stream)
                            reader = csv.DictReader(sanitized_stream)
                            self._batch_fields = list(reader.fieldnames or [])
                            self._batch_rows = list(reader)
                    rows = self._batch_rows
                    removed = [row for row in rows if row.get("Event_ID") == event_id]
                    if not removed:
                        return True
                    for row in removed:
                        self._unlink_gallery_row_images(row)
                    self._batch_rows = [row for row in rows if row.get("Event_ID") != event_id]
                    self._batch_dirty = True
                    self._dashboard_dirty = True
                    return True

                if not log_file.exists():
                    return True
                with log_file.open(newline="", encoding="utf-8", errors="replace") as stream:
                    sanitized_stream = (line.replace("\0", "") for line in stream)
                    reader = csv.DictReader(sanitized_stream)
                    fields = list(reader.fieldnames or [])
                    rows = list(reader)
                removed = [row for row in rows if row.get("Event_ID") == event_id]
                if not removed:
                    return True
                for row in removed:
                    self._unlink_gallery_row_images(row)
                self._rewrite_csv_atomic(
                    log_file,
                    fields,
                    [row for row in rows if row.get("Event_ID") != event_id],
                )
                self._update_dashboard_html()
                return True
            except (OSError, ValueError) as exc:
                self.logger.error("Gallery retention failed for %s: %s", event_id, exc)
                return False

    def _append_to_log(
        self,
        timestamp: str,
        event_id: str,
        threat_category: str,
        class_name: str,
        confidence: float,
        track_id: int,
        zone: str,
        crop_filename: str,
        overview_filename: str,
    ) -> None:
        """Appends a new intrusion record to detected_intruder/intruder_log.csv."""
        log_file = self.detected_intruder_dir / "intruder_log.csv"
        needs_header = not log_file.exists() or log_file.stat().st_size == 0
        if self._batch_depth > 0 and self._batch_rows is not None and self._batch_fields:
            new_row = {
                "Timestamp": timestamp,
                "Event_ID": event_id,
                "Threat_Category": threat_category.upper(),
                "Class_Name": class_name.upper(),
                "Confidence": f"{confidence:.2f}",
                "Track_ID": str(track_id),
                "Zone": zone,
                "Crop_Image": crop_filename,
                "Overview_Image": overview_filename,
            }
            self._batch_rows.append(new_row)
            self._batch_dirty = True
        try:
            with open(log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if needs_header:
                    writer.writerow([
                        "Timestamp",
                        "Event_ID",
                        "Threat_Category",
                        "Class_Name",
                        "Confidence",
                        "Track_ID",
                        "Zone",
                        "Crop_Image",
                        "Overview_Image",
                    ])
                writer.writerow([
                    timestamp,
                    event_id,
                    threat_category.upper(),
                    class_name.upper(),
                    f"{confidence:.2f}",
                    track_id,
                    zone,
                    crop_filename,
                    overview_filename,
                ])

            # Also append to dated intruder_log.csv
            try:
                date_str = timestamp[:10] if (timestamp and len(timestamp) >= 10) else datetime.now().strftime("%Y-%m-%d")
                dated_dir = self.detected_intruder_dir / date_str
                dated_dir.mkdir(parents=True, exist_ok=True)
                dated_log = dated_dir / "intruder_log.csv"
                needs_dated_header = not dated_log.exists() or dated_log.stat().st_size == 0
                with open(dated_log, "a", newline="", encoding="utf-8") as df:
                    dwriter = csv.writer(df)
                    if needs_dated_header:
                        dwriter.writerow([
                            "Timestamp", "Event_ID", "Threat_Category", "Class_Name",
                            "Confidence", "Track_ID", "Zone", "Crop_Image", "Overview_Image",
                        ])
                    dwriter.writerow([
                        timestamp, event_id, threat_category.upper(), class_name.upper(),
                        f"{confidence:.2f}", track_id, zone, crop_filename, overview_filename,
                    ])
            except Exception as dcsv_err:
                self.logger.warning("Failed writing dated CSV: %s", dcsv_err)
        except Exception as exc:
            self.logger.error("Failed writing to intruder_log.csv: %s", exc)

    def _write_dashboard_now(self) -> None:
        sys_info = None
        if callable(self.system_info_provider):
            try:
                sys_info = self.system_info_provider()
            except Exception:
                sys_info = None
        with self._gallery_lock:
            write_dashboard_files(
                self.detected_intruder_dir,
                system_info=sys_info,
                logger=self.logger,
                sync_index=True,
            )
            self._last_dashboard_write = time.monotonic()

    def _dashboard_worker(self) -> None:
        while not self._dashboard_stop.is_set():
            self._dashboard_event.wait(timeout=0.5)
            if self._dashboard_stop.is_set():
                break
            if not self._dashboard_event.is_set():
                continue
            elapsed = time.monotonic() - self._last_dashboard_write
            if elapsed < self.dashboard_debounce_seconds:
                wait_rem = min(0.5, self.dashboard_debounce_seconds - elapsed)
                if self._dashboard_stop.wait(wait_rem):
                    break
            self._dashboard_event.clear()
            try:
                self._write_dashboard_now()
            except Exception as exc:
                self.logger.error("Async dashboard refresh failed: %s", exc)
        if self._dashboard_event.is_set():
            self._dashboard_event.clear()
            try:
                self._write_dashboard_now()
            except Exception as exc:
                self.logger.error("Final dashboard refresh failed: %s", exc)

    def close(self) -> None:
        """Flushes any pending gallery batches and stops async dashboard worker cleanly."""
        while self._batch_depth > 0:
            self.end_gallery_batch()
        if self._dashboard_thread is not None:
            self._dashboard_stop.set()
            self._dashboard_event.set()
            if self._dashboard_thread.is_alive():
                self._dashboard_thread.join(timeout=5.0)
            self._dashboard_thread = None

    def _update_dashboard_html(self) -> None:
        """Generates or updates the responsive cyber-tactical live dashboard in detected_intruder/."""
        if self._batch_depth > 0:
            self._dashboard_dirty = True
            return
        if self.async_dashboard_refresh and not self._dashboard_stop.is_set():
            if self._dashboard_thread is None or not self._dashboard_thread.is_alive():
                self._dashboard_stop.clear()
                self._dashboard_thread = threading.Thread(
                    target=self._dashboard_worker,
                    name="GalleryDashboardWorker",
                    daemon=True,
                )
                self._dashboard_thread.start()
            self._dashboard_event.set()
            return
        self._write_dashboard_now()


def _format_system_summary(system_info: Optional[dict[str, Any]]) -> dict[str, str]:
    """Formats escaped initial values for the live dashboard HTML from truthful system info."""
    info = system_info or build_standalone_info()
    det = info.get("detector", {}) or {}
    cam = info.get("camera", {}) or {}
    trk = info.get("tracker", {}) or {}
    hw = info.get("hardware", {}) or {}
    met = info.get("metrics", {}) or {}
    hlt = info.get("health", {}) or {}
    sub = info.get("subsystems", {}) or {}

    model_name = str(det.get("model_name") or "Unknown")
    model_file = str(det.get("model_file") or det.get("model_path") or "Unknown")
    backend_label = str(det.get("backend_label") or det.get("backend") or "Unknown")
    imgsz = det.get("imgsz")
    res_tag = f"{imgsz}×{imgsz}" if imgsz else "Auto"
    conf_val = det.get("confidence_threshold")
    conf_str = f"conf ≥ {float(conf_val):.2f}" if isinstance(conf_val, (int, float)) else "conf: N/A"
    classes = det.get("target_classes") or []
    classes_str = ", ".join(str(c) for c in classes) if classes else "all"

    tracker_label = str(trk.get("label") or trk.get("type") or "Unknown")
    tracker_type = str(trk.get("type") or "unknown")

    cam_label = str(cam.get("label") or "Unknown Camera")
    cam_res = str(cam.get("resolution") or "N/A")
    cam_fps = cam.get("target_fps")
    cam_fps_str = f"@ {cam_fps} FPS" if cam_fps else ""
    if cam.get("connected") is True:
        cam_conn = "CONNECTED"
    elif cam.get("connected") is False:
        cam_conn = "DISCONNECTED"
    else:
        cam_conn = "STANDBY"

    pipeline_running = bool(info.get("pipeline_running"))
    server_mode = str(info.get("server_mode") or "standalone_gallery")
    if pipeline_running:
        mode_label = "LIVE PIPELINE"
    elif server_mode == "standby":
        mode_label = "STANDBY"
    else:
        mode_label = "STANDALONE"

    fps_proc = met.get("fps_processing")
    fps_acq = met.get("fps_acquisition")
    fps_val = fps_proc if (isinstance(fps_proc, (int, float)) and fps_proc > 0) else fps_acq
    fps_display = f"{float(fps_val):.1f} FPS" if isinstance(fps_val, (int, float)) and fps_val > 0 else ("-- FPS" if pipeline_running else "OFFLINE")
    inf_ms = met.get("avg_inference_ms")
    pipe_ms = met.get("avg_pipeline_ms")
    inf_str = f"{float(inf_ms):.1f} ms" if isinstance(inf_ms, (int, float)) and inf_ms > 0 else "--"
    pipe_str = f"{float(pipe_ms):.1f} ms" if isinstance(pipe_ms, (int, float)) and pipe_ms > 0 else "--"

    temp_c = hw.get("primary_temp_c")
    temp_display = f"{float(temp_c):.1f}°C" if isinstance(temp_c, (int, float)) else "N/A"
    device_model = str(hw.get("device_model") or "Linux Host")
    ram_used = hw.get("ram_used_mb")
    ram_total = hw.get("ram_total_mb")
    ram_str = f"RAM {ram_used}/{ram_total} MB" if (ram_used is not None and ram_total is not None) else ""

    health_state = str(hlt.get("state") or ("HEALTHY" if pipeline_running else "OFFLINE"))
    scene_q = str(hlt.get("scene_quality") or "N/A")
    lora_info = sub.get("lora", {}) or {}
    if not lora_info.get("enabled"):
        lora_str = "LoRa: Off"
    elif lora_info.get("hardware_ready"):
        lora_str = f"LoRa: TX ({lora_info.get('broadcast_count', 0)})"
    else:
        lora_str = "LoRa: Standby"
    cloud_info = sub.get("cloud_sync", {}) or {}
    cloud_str = "Drive: On" if cloud_info.get("enabled") else "Drive: Off"

    gimbal_supported = bool(cam.get("gimbal_supported", False))
    zoom_supported = bool(cam.get("zoom_supported", False))
    zoom_level = float(cam.get("zoom_level", 1.0) or 1.0)
    max_zoom = float(cam.get("max_zoom_level", 6.0) or 6.0)
    if gimbal_supported:
        gimbal_badge = f"SIYI PTZ GIMBAL READY · ZOOM {zoom_level:.1f}×"
    elif zoom_supported:
        gimbal_badge = f"PI CAM DIGITAL ZOOM READY ({zoom_level:.1f}× / {max_zoom:.0f}× MAX)"
    else:
        gimbal_badge = "FIXED CAMERA OPTICS (PTZ N/A · DIGITAL CROP)"

    core_summary = f"{model_name} ({model_file}) · {backend_label} · {tracker_label} · {cam_label}"
    e = lambda v: html.escape(str(v), quote=True)
    return {
        "device_id": e(info.get("device_id") or "jetson_node"),
        "mode_label": e(mode_label),
        "core_summary": e(core_summary),
        "model_name": e(model_name),
        "model_meta": e(f"{model_file} · {backend_label} · {res_tag}"),
        "tracker_name": e(tracker_label),
        "tracker_meta": e(f"{tracker_type} · {conf_str} · classes: {classes_str}"),
        "camera_name": e(cam_label),
        "camera_meta": e(f"{cam_res} {cam_fps_str} · {cam_conn}".strip()),
        "fps_display": e(fps_display),
        "latency_meta": e(f"Infer: {inf_str} · Loop: {pipe_str}"),
        "temp_display": e(temp_display),
        "hardware_meta": e(" · ".join(p for p in (device_model, ram_str) if p)),
        "health_state": e(health_state),
        "health_meta": e(f"Scene: {scene_q} · {lora_str} · {cloud_str}"),
        "gimbal_badge": e(gimbal_badge),
    }


def _resolve_gallery_image_relpath(detected_intruder_dir: Path, filename: str, timestamp: str = "") -> str:
    """Validates gallery image filename and falls back to YYYY-MM-DD/ copy if root file was pruned."""
    if not isinstance(filename, str) or not re.fullmatch(r"[A-Za-z0-9_-]+\.jpg", filename):
        return ""
    if (detected_intruder_dir / filename).is_file():
        return filename

    candidate_dates: list[str] = []
    if isinstance(timestamp, str) and len(timestamp) >= 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", timestamp[:10]):
        candidate_dates.append(timestamp[:10])
    m_date = re.match(r"^(?:CROP|OVERVIEW)_(\d{4})(\d{2})(\d{2})_", filename)
    if m_date:
        d_str = f"{m_date.group(1)}-{m_date.group(2)}-{m_date.group(3)}"
        if d_str not in candidate_dates:
            candidate_dates.append(d_str)

    for d_str in candidate_dates:
        if (detected_intruder_dir / d_str / filename).is_file():
            return f"{d_str}/{filename}"
    return filename


def render_live_dashboard_html(detected_intruder_dir: Path, system_info: Optional[dict[str, Any]] = None) -> str:
    """Renders the live tactical dashboard HTML from intruder_log.csv and live system telemetry."""
    detected_intruder_dir = Path(detected_intruder_dir).resolve()
    log_file = detected_intruder_dir / "intruder_log.csv"
    total_intrusions = 0
    human_count = 0
    flying_count = 0
    animal_count = 0
    recent_deque: collections.deque[dict[str, str]] = collections.deque(maxlen=48)
    if log_file.exists():
        try:
            with open(log_file, "r", encoding="utf-8", errors="replace", newline="") as f:
                sanitized_stream = (line.replace("\0", "") for line in f)
                reader = csv.reader(sanitized_stream)
                header: Optional[list[str]] = None
                evt_idx = 1
                cat_idx = 2
                for cols in reader:
                    if not cols:
                        continue
                    if header is None:
                        header = cols
                        if "Event_ID" in header:
                            evt_idx = header.index("Event_ID")
                        if "Threat_Category" in header:
                            cat_idx = header.index("Threat_Category")
                        continue
                    if len(cols) > len(header):
                        continue
                    if len(cols) < len(header):
                        cols = cols + [""] * (len(header) - len(cols))
                    evt_id = cols[evt_idx].strip() if evt_idx < len(cols) else ""
                    if not evt_id or evt_id == "Event_ID":
                        continue
                    total_intrusions += 1
                    cat_u = cols[cat_idx].upper() if cat_idx < len(cols) else ""
                    if "HUMAN" in cat_u:
                        human_count += 1
                    elif "FLYING" in cat_u:
                        flying_count += 1
                    elif "ANIMAL" in cat_u:
                        animal_count += 1
                    recent_deque.append(dict(zip(header, cols)))
        except Exception:
            pass

    other_count = total_intrusions - (human_count + flying_count + animal_count)
    recent_rows = list(reversed(recent_deque))
    cards_html = []
    for raw in recent_rows:
        raw = dict(raw)
        ts_val = raw.get("Timestamp", "")
        for key in ("Crop_Image", "Overview_Image"):
            raw[key] = _resolve_gallery_image_relpath(detected_intruder_dir, raw.get(key, ""), ts_val)
        r = {key: html.escape(str(value), quote=True) for key, value in raw.items()}
        cat = r.get("Threat_Category", "THREAT").upper()
        cls = r.get("Class_Name", "TARGET").upper()
        conf = r.get("Confidence", "1.00")
        ts = r.get("Timestamp", "")
        tid = r.get("Track_ID", "0")
        crop_img = r.get("Crop_Image", "")
        overview_img = r.get("Overview_Image", "")

        if "HUMAN" in cat:
            badge_bg = "#dc2626"
            badge_border = "#ef4444"
        elif "FLYING" in cat:
            badge_bg = "#9333ea"
            badge_border = "#a855f7"
        elif "ANIMAL" in cat:
            badge_bg = "#d97706"
            badge_border = "#f59e0b"
        elif "VEHICLE" in cat:
            badge_bg = "#0284c7"
            badge_border = "#38bdf8"
        else:
            badge_bg = "#ca8a04"
            badge_border = "#eab308"

        try:
            conf_pct = f"{float(conf) * 100:.0f}%"
        except ValueError:
            conf_pct = "N/A"

        card = f"""
            <div class="card" data-crop="{crop_img}">
                <div class="card-badge" style="background:{badge_bg}; border-color:{badge_border};">
                    ● {cat}
                </div>
                <div class="img-container">
                    <img src="{crop_img}" alt="{cls}" loading="lazy">
                </div>
                <div class="card-info">
                    <div class="class-title">{cls} <span class="conf">{conf_pct}</span></div>
                    <div class="meta-row"><span>Time:</span> {ts}</div>
                    <div class="meta-row"><span>Track ID:</span> #{tid} | <span>Zone:</span> {r.get('Zone', 'scene')}</div>
                    <div class="card-actions">
                        <a href="{overview_img}" target="_blank" class="btn-view">View Full Overview ↗</a>
                    </div>
                </div>
            </div>
            """
        cards_html.append(card)

    cards_body = "\n".join(cards_html) if cards_html else "<div class='empty-notice'>No captures have been saved in this gallery.</div>"
    sys_vals = _format_system_summary(system_info)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Tactical AI Surveillance — Live Threat Dashboard</title>
    <style>
        :root {{
            --bg-main: #0a0c10;
            --bg-card: #131720;
            --bg-card-hover: #1a202c;
            --border-color: #232b38;
            --text-main: #e2e8f0;
            --text-muted: #8b9bb4;
            --accent-cyan: #06b6d4;
            --accent-green: #10b981;
            --accent-amber: #f59e0b;
            --accent-red: #ef4444;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; }}
        body {{ background-color: var(--bg-main); color: var(--text-main); padding: 24px; min-height: 100vh; }}

        .header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; border-bottom: 1px solid var(--border-color); padding-bottom: 16px; margin-bottom: 18px; }}
        .header-title {{ display: flex; align-items: center; gap: 12px; }}
        .live-dot {{ width: 12px; height: 12px; background: var(--accent-green); border-radius: 50%; box-shadow: 0 0 10px var(--accent-green); animation: pulse 1.5s infinite; flex-shrink: 0; }}
        @keyframes pulse {{ 0% {{ opacity: 0.4; transform: scale(0.9); }} 50% {{ opacity: 1; transform: scale(1.1); }} 100% {{ opacity: 0.4; transform: scale(0.9); }} }}
        h1 {{ font-size: 1.35rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; }}
        .core-sub {{ font-size: 0.78rem; color: var(--text-muted); margin-top: 4px; }}
        .core-sub code {{ color: var(--accent-cyan); background: rgba(6, 182, 212, 0.1); padding: 2px 6px; border-radius: 4px; }}
        .header-status {{ font-size: 0.82rem; color: var(--text-muted); text-align: right; }}
        .mode-pill {{ display: inline-block; font-size: 0.72rem; font-weight: 700; padding: 3px 9px; border-radius: 4px; border: 1px solid var(--accent-cyan); color: var(--accent-cyan); background: rgba(6, 182, 212, 0.12); margin-bottom: 4px; letter-spacing: 0.05em; }}

        /* Live System Telemetry Strip */
        .sys-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 20px; }}
        .sys-card {{ background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 12px 14px; }}
        .sys-label {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-muted); margin-bottom: 4px; }}
        .sys-value {{ font-size: 1.05rem; font-weight: 700; color: #f8fafc; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
        .sys-sub {{ font-size: 0.74rem; color: var(--text-muted); margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
        .health-ok {{ color: var(--accent-green); }}
        .health-warn {{ color: var(--accent-amber); }}
        .health-err {{ color: var(--accent-red); }}

        /* Tactical Preview & Gimbal Remote Deck */
        .preview-card {{ background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; margin-bottom: 24px; overflow: hidden; }}
        .preview-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; padding: 12px 18px; border-bottom: 1px solid var(--border-color); background: rgba(0,0,0,0.3); }}
        .preview-title-box {{ display: flex; align-items: center; gap: 10px; font-size: 0.88rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; }}
        .preview-dot {{ width: 9px; height: 9px; background: var(--accent-green); border-radius: 50%; box-shadow: 0 0 6px var(--accent-green); }}
        .eco-badge {{ background: rgba(6, 182, 212, 0.15); color: var(--accent-cyan); font-size: 0.7rem; font-weight: 700; padding: 3px 8px; border-radius: 4px; border: 1px solid rgba(6, 182, 212, 0.4); }}
        .preview-btn-group {{ display: flex; align-items: center; gap: 10px; }}
        .btn-ctrl {{ background: transparent; border: 1px solid var(--border-color); color: var(--text-muted); padding: 5px 12px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; cursor: pointer; text-transform: uppercase; transition: all 0.2s; }}
        .btn-ctrl:hover {{ color: var(--text-main); border-color: var(--accent-cyan); background: rgba(6, 182, 212, 0.1); }}
        .status-live {{ font-size: 0.78rem; font-weight: 700; color: var(--accent-green); }}
        .status-paused {{ font-size: 0.78rem; font-weight: 700; color: #f59e0b; }}

        .preview-main-body {{ display: flex; flex-direction: row; flex-wrap: wrap; background: #07090d; }}
        .preview-viewport {{ flex: 1 1 540px; min-width: 320px; background: #000; display: flex; justify-content: center; align-items: center; position: relative; min-height: 340px; border-right: 1px solid var(--border-color); }}
        .preview-viewport img {{ width: 100%; height: auto; max-height: 480px; object-fit: contain; display: block; }}
        .paused-cover {{ position: absolute; inset: 0; background: rgba(10, 12, 16, 0.94); display: flex; flex-direction: column; justify-content: center; align-items: center; gap: 6px; }}
        .cover-title {{ font-size: 1.1rem; font-weight: 700; color: var(--text-main); letter-spacing: 0.05em; }}
        .cover-subtitle {{ font-size: 0.8rem; color: var(--text-muted); }}

        .gimbal-deck {{ flex: 0 0 310px; padding: 18px; background: #0f131a; display: flex; flex-direction: column; justify-content: flex-start; }}
        .deck-title {{ font-size: 0.75rem; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px; text-align: center; }}
        .deck-support {{ font-size: 0.68rem; font-weight: 600; color: var(--accent-amber); text-align: center; margin-bottom: 10px; }}

        .dpad-box {{ display: flex; flex-direction: column; align-items: center; gap: 6px; margin: 0 auto; width: 160px; }}
        .dpad-mid-row {{ display: flex; justify-content: center; gap: 6px; width: 100%; }}
        .dpad-btn {{ width: 46px; height: 44px; background: #1a2230; border: 1px solid #2d3b4e; color: #38bdf8; font-size: 1.15rem; font-weight: bold; border-radius: 6px; cursor: pointer; display: flex; align-items: center; justify-content: center; transition: all 0.12s; user-select: none; }}
        .dpad-btn:hover {{ background: #0284c7; color: #fff; border-color: #38bdf8; box-shadow: 0 0 10px rgba(56, 189, 248, 0.4); }}
        .dpad-btn:active, .dpad-btn.active {{ transform: scale(0.92); background: #0369a1; }}
        .dpad-center {{ background: #111827; border-color: #06b6d4; color: #06b6d4; font-size: 1.3rem; }}
        .dpad-center:hover {{ background: #0891b2; color: #fff; }}

        .deck-readout {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.74rem; color: #38bdf8; background: #07090e; border: 1px solid #1e293b; padding: 8px 10px; border-radius: 4px; text-align: center; margin-top: 14px; min-height: 32px; display: flex; align-items: center; justify-content: center; }}

        .optics-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 4px; }}
        .opt-btn {{ background: #161e2b; border: 1px solid #283548; color: #cbd5e1; font-size: 0.73rem; font-weight: 600; padding: 7px 6px; border-radius: 4px; cursor: pointer; text-transform: uppercase; transition: all 0.15s; text-align: center; }}
        .opt-btn:hover:not(:disabled) {{ background: #1e293b; color: #fff; border-color: var(--accent-cyan); }}
        .opt-btn:active:not(:disabled), .opt-btn.active {{ transform: scale(0.95); background: rgba(6, 182, 212, 0.2); }}
        .opt-btn:disabled {{ opacity: 0.42; cursor: not-allowed; border-color: #1e293b; }}

        .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 28px; }}
        .kpi-card {{ background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; padding: 16px; }}
        .kpi-label {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-muted); margin-bottom: 8px; }}
        .kpi-value {{ font-size: 1.8rem; font-weight: 800; }}
        .kpi-val-human {{ color: #ef4444; }}
        .kpi-val-fly {{ color: #a855f7; }}
        .kpi-val-animal {{ color: #f59e0b; }}
        .kpi-val-total {{ color: var(--accent-cyan); }}

        .gallery-title {{ font-size: 1.1rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 16px; display: flex; justify-content: space-between; align-items: center; }}
        .gallery-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 18px; }}

        .card {{ background: var(--bg-card); border: 1px solid var(--border-color); border-radius: 8px; overflow: hidden; position: relative; transition: transform 0.2s, border-color 0.2s; }}
        .card:hover {{ transform: translateY(-3px); border-color: var(--accent-cyan); }}
        .card-badge {{ position: absolute; top: 10px; left: 10px; color: #fff; font-size: 0.7rem; font-weight: 700; padding: 3px 8px; border-radius: 4px; border: 1px solid transparent; letter-spacing: 0.05em; z-index: 2; box-shadow: 0 2px 6px rgba(0,0,0,0.5); }}

        .img-container {{ width: 100%; height: 180px; background: #000; overflow: hidden; display: flex; align-items: center; justify-content: center; }}
        .img-container img {{ width: 100%; height: 100%; object-fit: cover; transition: transform 0.3s; }}
        .card:hover .img-container img {{ transform: scale(1.05); }}

        .card-info {{ padding: 14px; }}
        .class-title {{ font-size: 1.05rem; font-weight: 700; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
        .conf {{ font-size: 0.8rem; color: var(--accent-green); background: rgba(16, 185, 129, 0.15); padding: 2px 6px; border-radius: 4px; }}
        .meta-row {{ font-size: 0.78rem; color: var(--text-muted); margin-bottom: 4px; }}
        .meta-row span {{ color: var(--text-main); font-weight: 500; }}

        .card-actions {{ margin-top: 12px; }}
        .btn-view {{ display: block; text-align: center; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; color: var(--accent-cyan); text-decoration: none; border: 1px solid var(--accent-cyan); padding: 6px 10px; border-radius: 4px; transition: background 0.2s; }}
        .btn-view:hover {{ background: rgba(6, 182, 212, 0.15); }}

        .empty-notice {{ grid-column: 1 / -1; padding: 60px; text-align: center; color: var(--text-muted); font-size: 1.1rem; border: 1px dashed var(--border-color); border-radius: 8px; }}
    </style>
</head>
<body>
    <div class="header">
        <div class="header-title">
            <div class="live-dot"></div>
            <div>
                <h1>Tactical AI Intrusion Detection System</h1>
                <div class="core-sub">NODE: <code id="sysDeviceId">{sys_vals['device_id']}</code> · STACK: <code id="coreStackSummary">{sys_vals['core_summary']}</code></div>
            </div>
        </div>
        <div class="header-status">
            <div class="mode-pill" id="serverModeBadge">{sys_vals['mode_label']}</div>
            <div>Stream: <code>/stream.mjpg</code> · Status API: <code>/api/status</code></div>
        </div>
    </div>

    <!-- True Live System Telemetry & Active Pipeline Info -->
    <div class="sys-grid">
        <div class="sys-card">
            <div class="sys-label">Detection Model</div>
            <div class="sys-value" id="sysModelName">{sys_vals['model_name']}</div>
            <div class="sys-sub" id="sysModelMeta">{sys_vals['model_meta']}</div>
        </div>
        <div class="sys-card">
            <div class="sys-label">Tracker Engine</div>
            <div class="sys-value" id="sysTrackerName">{sys_vals['tracker_name']}</div>
            <div class="sys-sub" id="sysTrackerMeta">{sys_vals['tracker_meta']}</div>
        </div>
        <div class="sys-card">
            <div class="sys-label">Camera Source</div>
            <div class="sys-value" id="sysCameraName">{sys_vals['camera_name']}</div>
            <div class="sys-sub" id="sysCameraMeta">{sys_vals['camera_meta']}</div>
        </div>
        <div class="sys-card">
            <div class="sys-label">Live Throughput</div>
            <div class="sys-value" id="sysFpsVal">{sys_vals['fps_display']}</div>
            <div class="sys-sub" id="sysLatencyMeta">{sys_vals['latency_meta']}</div>
        </div>
        <div class="sys-card">
            <div class="sys-label">Compute & Thermal</div>
            <div class="sys-value" id="sysThermalVal">{sys_vals['temp_display']}</div>
            <div class="sys-sub" id="sysHardwareMeta">{sys_vals['hardware_meta']}</div>
        </div>
        <div class="sys-card">
            <div class="sys-label">System Health</div>
            <div class="sys-value" id="sysHealthState">{sys_vals['health_state']}</div>
            <div class="sys-sub" id="sysHealthMeta">{sys_vals['health_meta']}</div>
        </div>
    </div>

    <!-- Live Tactical Preview Screen & Gimbal Remote Control Console -->
    <div class="preview-card">
        <div class="preview-header">
            <div class="preview-title-box">
                <span class="preview-dot"></span>
                <span>OPTICAL RADAR & LIVE TACTICAL HUD PREVIEW</span>
                <span class="eco-badge">ECO-STREAM: ~4 FPS (0.4% CPU)</span>
            </div>
            <div class="preview-btn-group">
                <button id="toggleBtn" onclick="toggleStream()" class="btn-ctrl">⏸ Pause Stream</button>
                <button onclick="refreshSnapshot()" class="btn-ctrl">↻ Snapshot</button>
                <span id="streamStatusBadge" class="status-live">● CONNECTED</span>
            </div>
        </div>

        <div class="preview-main-body">
            <!-- Left: Live Video Stream -->
            <div class="preview-viewport">
                <img id="liveFeed" src="/stream.mjpg" alt="Tactical Camera Feed" onerror="handleStreamError(this)">
                <div id="pausedPlaceholder" class="paused-cover" style="display:none;">
                    <div class="cover-title">STREAM PAUSED</div>
                    <div class="cover-subtitle">Zero Jetson CPU & bandwidth utilization</div>
                    <button onclick="toggleStream()" class="btn-ctrl" style="margin-top:12px; border-color:var(--accent-cyan); color:var(--accent-cyan);">▶ Resume Live Feed</button>
                </div>
            </div>

            <!-- Right: Interactive Tactical Gimbal & Optics Control Deck -->
            <div class="gimbal-deck">
                <div class="deck-title">CAMERA GIMBAL CONTROL</div>
                <div id="gimbalSupportBadge" class="deck-support">{sys_vals['gimbal_badge']}</div>

                <!-- D-Pad Directional Controller -->
                <div class="dpad-box">
                    <button id="btnUp" class="dpad-btn dpad-up" onclick="sendGimbalCmd('up')" title="Tilt Up (↑ or W)">▲</button>
                    <div class="dpad-mid-row">
                        <button id="btnLeft" class="dpad-btn dpad-left" onclick="sendGimbalCmd('left')" title="Pan Left (← or A)">◀</button>
                        <button id="btnCenter" class="dpad-btn dpad-center" onclick="sendGimbalCmd('center')" title="Recenter Forward (C or Space)">⌖</button>
                        <button id="btnRight" class="dpad-btn dpad-right" onclick="sendGimbalCmd('right')" title="Pan Right (→ or D)">▶</button>
                    </div>
                    <button id="btnDown" class="dpad-btn dpad-down" onclick="sendGimbalCmd('down')" title="Tilt Down (↓ or S)">▼</button>
                </div>

                <!-- Live Control Telemetry Feedback -->
                <div id="gimbalReadout" class="deck-readout">READY: TAP BUTTONS OR USE ARROW KEYS</div>

                <!-- Optics & Zoom Controls -->
                <div class="deck-title" style="margin-top:14px;">OPTICS & ZOOM</div>
                <div class="optics-grid">
                    <button id="btnZoomIn" class="opt-btn" onclick="sendGimbalCmd('zoom_in')" title="Smooth Zoom In (+)">🔍+ ZOOM IN</button>
                    <button id="btnZoomOut" class="opt-btn" onclick="sendGimbalCmd('zoom_out')" title="Smooth Zoom Out (-)">🔍- ZOOM OUT</button>
                    <button id="btnZoomReset" class="opt-btn" onclick="sendGimbalCmd('zoom_reset')" title="Reset Zoom to 1.0x (0)">1.0× RESET</button>
                    <button id="btnAutofocus" class="opt-btn" onclick="sendGimbalCmd('autofocus')" title="Trigger Hardware Autofocus (F)">🎯 AUTOFOCUS</button>
                    <button id="btnFocusNear" class="opt-btn" onclick="sendGimbalCmd('focus_near')" title="Focus Near ([)">🔎 NEAR (-)</button>
                    <button id="btnFocusFar" class="opt-btn" onclick="sendGimbalCmd('focus_far')" title="Focus Far (])">🔎 FAR (+)</button>
                </div>
            </div>
        </div>
    </div>

    <div class="kpi-row">
        <div class="kpi-card">
            <div class="kpi-label">Saved Captures</div>
            <div class="kpi-value kpi-val-total">{total_intrusions}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Human Captures</div>
            <div class="kpi-value kpi-val-human">{human_count}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Flying Class Captures</div>
            <div class="kpi-value kpi-val-fly">{flying_count}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Animals Detected</div>
            <div class="kpi-value kpi-val-animal">{animal_count}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Other Captures</div>
            <div class="kpi-value">{other_count}</div>
        </div>
    </div>

    <div class="gallery-title">
        <span>Captured Threat Gallery (Latest Captures & Crops)</span>
        <span style="font-size:0.8rem; color:var(--text-muted); font-weight:normal;">Showing {len(recent_rows)} recent events</span>
    </div>

    <div class="gallery-grid">
        {cards_body}
    </div>

    <script>
        let isStreaming = true;
        const img = document.getElementById("liveFeed");
        const pausedCover = document.getElementById("pausedPlaceholder");
        const toggleBtn = document.getElementById("toggleBtn");
        const statusBadge = document.getElementById("streamStatusBadge");
        const readout = document.getElementById("gimbalReadout");

        async function refreshSystemStatus() {{
            if (window.location.protocol === "file:") return;
            try {{
                const res = await fetch("/api/status", {{ cache: "no-store" }});
                if (!res.ok) return;
                const data = await res.json();
                const det = data.detector || {{}};
                const cam = data.camera || {{}};
                const trk = data.tracker || {{}};
                const hw = data.hardware || {{}};
                const met = data.metrics || {{}};
                const hlt = data.health || {{}};
                const sub = data.subsystems || {{}};

                const setText = (id, val) => {{
                    const el = document.getElementById(id);
                    if (el && val !== undefined && val !== null) el.textContent = String(val);
                }};

                const modelName = det.model_name || "Unknown";
                const modelFile = det.model_file || det.model_path || "Unknown";
                const backendLabel = det.backend_label || det.backend || "Unknown";
                const imgszTag = det.imgsz ? `${{det.imgsz}}×${{det.imgsz}}` : "Auto";
                const trkLabel = trk.label || trk.type || "Unknown";
                const camLabel = cam.label || "Unknown Camera";

                setText("sysDeviceId", data.device_id || "jetson_node");
                setText("coreStackSummary", `${{modelName}} (${{modelFile}}) · ${{backendLabel}} · ${{trkLabel}} · ${{camLabel}}`);
                setText("serverModeBadge", data.pipeline_running ? "LIVE PIPELINE" : (data.server_mode === "standby" ? "STANDBY" : "STANDALONE"));

                setText("sysModelName", modelName);
                setText("sysModelMeta", `${{modelFile}} · ${{backendLabel}} · ${{imgszTag}}`);

                const confStr = (typeof det.confidence_threshold === "number") ? `conf ≥ ${{det.confidence_threshold.toFixed(2)}}` : "conf: N/A";
                const clsStr = Array.isArray(det.target_classes) && det.target_classes.length ? det.target_classes.join(", ") : "all";
                setText("sysTrackerName", trkLabel);
                setText("sysTrackerMeta", `${{trk.type || "unknown"}} · ${{confStr}} · classes: ${{clsStr}}`);

                const camConn = cam.connected === true ? "CONNECTED" : (cam.connected === false ? "DISCONNECTED" : "STANDBY");
                const fpsHint = cam.target_fps ? `@ ${{cam.target_fps}} FPS` : "";
                setText("sysCameraName", camLabel);
                setText("sysCameraMeta", `${{cam.resolution || "N/A"}} ${{fpsHint}} · ${{camConn}}`.trim());

                const fpsVal = (typeof met.fps_processing === "number" && met.fps_processing > 0) ? met.fps_processing : met.fps_acquisition;
                const fpsText = (typeof fpsVal === "number" && fpsVal > 0) ? `${{fpsVal.toFixed(1)}} FPS` : (data.pipeline_running ? "-- FPS" : "OFFLINE");
                const infText = (typeof met.avg_inference_ms === "number" && met.avg_inference_ms > 0) ? `${{met.avg_inference_ms.toFixed(1)}} ms` : "--";
                const pipeText = (typeof met.avg_pipeline_ms === "number" && met.avg_pipeline_ms > 0) ? `${{met.avg_pipeline_ms.toFixed(1)}} ms` : "--";
                setText("sysFpsVal", fpsText);
                setText("sysLatencyMeta", `Infer: ${{infText}} · Loop: ${{pipeText}}`);

                const tempText = (typeof hw.primary_temp_c === "number") ? `${{hw.primary_temp_c.toFixed(1)}}°C` : "N/A";
                const ramText = (hw.ram_used_mb !== undefined && hw.ram_total_mb !== undefined && hw.ram_total_mb !== null) ? `RAM ${{hw.ram_used_mb}}/${{hw.ram_total_mb}} MB` : "";
                setText("sysThermalVal", tempText);
                setText("sysHardwareMeta", [hw.device_model || "Linux Host", ramText].filter(Boolean).join(" · "));

                const hState = hlt.state || (data.pipeline_running ? "HEALTHY" : "OFFLINE");
                const hEl = document.getElementById("sysHealthState");
                if (hEl) {{
                    hEl.textContent = hState;
                    hEl.className = "sys-value " + (hState === "HEALTHY" ? "health-ok" : (hState === "DEGRADED" || hState === "STANDBY" ? "health-warn" : "health-err"));
                }}
                const lora = sub.lora || {{}};
                const loraTxt = !lora.enabled ? "LoRa: Off" : (lora.hardware_ready ? `LoRa: TX (${{lora.broadcast_count || 0}})` : "LoRa: Standby");
                const cloud = sub.cloud_sync || {{}};
                const cloudTxt = cloud.enabled ? "Drive: On" : "Drive: Off";
                setText("sysHealthMeta", `Scene: ${{hlt.scene_quality || "N/A"}} · ${{loraTxt}} · ${{cloudTxt}}`);

                const gBadge = document.getElementById("gimbalSupportBadge");
                const zLvl = (typeof cam.zoom_level === "number") ? cam.zoom_level : 1.0;
                const zMax = (typeof cam.max_zoom_level === "number") ? cam.max_zoom_level : 6.0;
                if (gBadge) {{
                    if (cam.gimbal_supported) {{
                        gBadge.textContent = `SIYI PTZ GIMBAL READY · ZOOM ${{zLvl.toFixed(1)}}×`;
                    }} else if (cam.zoom_supported) {{
                        gBadge.textContent = `PI CAM DIGITAL ZOOM READY (${{zLvl.toFixed(1)}}× / ${{zMax.toFixed(0)}}× MAX)`;
                    }} else {{
                        gBadge.textContent = "FIXED CAMERA OPTICS (PTZ N/A · DIGITAL CROP)";
                    }}
                }}
                const afSupported = cam.autofocus_supported !== false;
                for (const fid of ["btnAutofocus", "btnFocusNear", "btnFocusFar"]) {{
                    const fbtn = document.getElementById(fid);
                    if (fbtn) {{
                        fbtn.disabled = !afSupported;
                        if (!afSupported) {{
                            fbtn.title = "Focus N/A: IMX708 fixed/no VCM control on Jetson";
                        }}
                    }}
                }}
            }} catch (e) {{}}
        }}

        async function sendGimbalCmd(action) {{
            if (!readout) return;
            readout.textContent = "SENDING: " + action.toUpperCase() + "...";
            try {{
                const res = await fetch("/api/gimbal?action=" + encodeURIComponent(action), {{ method: "POST" }});
                if (res.ok) {{
                    const data = await res.json();
                    if (data.msg) {{
                        readout.textContent = data.msg;
                    }} else if (data.yaw !== undefined) {{
                        readout.textContent = `YAW: ${{data.yaw > 0 ? "+" : ""}}${{data.yaw.toFixed(1)}}° | PITCH: ${{data.pitch > 0 ? "+" : ""}}${{data.pitch.toFixed(1)}}°`;
                    }} else {{
                        readout.textContent = "CMD: " + action.toUpperCase() + " [OK]";
                    }}
                    const gBadge = document.getElementById("gimbalSupportBadge");
                    if (gBadge && typeof data.zoom === "number" && data.zoom_mode === "digital_roi") {{
                        gBadge.textContent = `PI CAM DIGITAL ZOOM READY (${{data.zoom.toFixed(1)}}× / 6× MAX)`;
                    }}
                }} else {{
                    readout.textContent = "CMD ERR: HTTP " + res.status;
                }}
            }} catch (err) {{
                readout.textContent = "NET ERR: " + err.message;
            }}
        }}

        function toggleStream() {{
            isStreaming = !isStreaming;
            if (isStreaming) {{
                pausedCover.style.display = "none";
                img.style.display = "block";
                img.src = "/stream.mjpg?t=" + Date.now();
                toggleBtn.textContent = "⏸ Pause Stream";
                statusBadge.textContent = "● CONNECTED";
                statusBadge.className = "status-live";
            }} else {{
                img.src = "";
                img.style.display = "none";
                pausedCover.style.display = "flex";
                toggleBtn.textContent = "▶ Resume Stream";
                statusBadge.textContent = "⏸ PAUSED";
                statusBadge.className = "status-paused";
            }}
        }}

        function refreshSnapshot() {{
            if (!isStreaming) {{
                pausedCover.style.display = "none";
                img.style.display = "block";
            }}
            img.src = "/live_preview.jpg?t=" + Date.now();
        }}

        function handleStreamError(el) {{
            setTimeout(() => {{
                if (isStreaming) {{
                    el.src = "/live_preview.jpg?t=" + Date.now();
                }}
            }}, 1200);
        }}

        let lastKeyTime = 0;
        window.addEventListener("keydown", (e) => {{
            if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"].includes(e.code)) {{
                e.preventDefault();
            }}
            const now = Date.now();
            if (now - lastKeyTime < 140) return;
            lastKeyTime = now;

            let btnId = null;
            if (e.code === "ArrowUp" || e.key.toLowerCase() === "w") {{
                sendGimbalCmd("up");
                btnId = "btnUp";
            }} else if (e.code === "ArrowDown" || e.key.toLowerCase() === "s") {{
                sendGimbalCmd("down");
                btnId = "btnDown";
            }} else if (e.code === "ArrowLeft" || e.key.toLowerCase() === "a") {{
                sendGimbalCmd("left");
                btnId = "btnLeft";
            }} else if (e.code === "ArrowRight" || e.key.toLowerCase() === "d") {{
                sendGimbalCmd("right");
                btnId = "btnRight";
            }} else if (e.key.toLowerCase() === "c" || e.code === "Space") {{
                sendGimbalCmd("center");
                btnId = "btnCenter";
            }} else if (e.key === "+" || e.key === "=") {{
                sendGimbalCmd("zoom_in");
                btnId = "btnZoomIn";
            }} else if (e.key === "-" || e.key === "_") {{
                sendGimbalCmd("zoom_out");
                btnId = "btnZoomOut";
            }} else if (e.key === "0") {{
                sendGimbalCmd("zoom_reset");
                btnId = "btnZoomReset";
            }} else if (e.key.toLowerCase() === "f") {{
                sendGimbalCmd("autofocus");
                btnId = "btnAutofocus";
            }} else if (e.key === "[" || e.key === "{{") {{
                sendGimbalCmd("focus_near");
                btnId = "btnFocusNear";
            }} else if (e.key === "]" || e.key === "}}") {{
                sendGimbalCmd("focus_far");
                btnId = "btnFocusFar";
            }}

            if (btnId) {{
                const btn = document.getElementById(btnId);
                if (btn) {{
                    btn.classList.add("active");
                    setTimeout(() => btn.classList.remove("active"), 160);
                }}
            }}
        }});

        refreshSystemStatus();
        setInterval(refreshSystemStatus, 3000);

        const existingGrid = document.querySelector(".gallery-grid");
        const renderedCrops = new Set(
            Array.from(existingGrid.querySelectorAll(".card[data-crop]")).map(el => el.getAttribute("data-crop"))
        );

        setInterval(async () => {{
            try {{
                const res = await fetch(window.location.pathname, {{ cache: "no-store" }});
                if (res.ok) {{
                    const text = await res.text();
                    const doc = new DOMParser().parseFromString(text, "text/html");

                    const newKpi = doc.querySelector(".kpi-row");
                    if (newKpi) {{
                        const curKpi = document.querySelector(".kpi-row");
                        if (curKpi && curKpi.innerHTML !== newKpi.innerHTML) {{
                            curKpi.innerHTML = newKpi.innerHTML;
                        }}
                    }}

                    const newTitle = doc.querySelector(".gallery-title");
                    if (newTitle) {{
                        const curTitle = document.querySelector(".gallery-title");
                        if (curTitle && curTitle.innerHTML !== newTitle.innerHTML) {{
                            curTitle.innerHTML = newTitle.innerHTML;
                        }}
                    }}

                    const incomingCards = Array.from(doc.querySelectorAll(".gallery-grid .card"));
                    const toPrepend = [];
                    for (const card of incomingCards) {{
                        const cropId = card.getAttribute("data-crop");
                        if (cropId && !renderedCrops.has(cropId)) {{
                            toPrepend.push(card);
                            renderedCrops.add(cropId);
                        }}
                    }}

                    if (toPrepend.length > 0) {{
                        const emptyNotice = existingGrid.querySelector(".empty-notice");
                        if (emptyNotice) emptyNotice.remove();

                        for (let i = toPrepend.length - 1; i >= 0; i--) {{
                            existingGrid.insertBefore(toPrepend[i], existingGrid.firstChild);
                        }}

                        while (existingGrid.children.length > 48) {{
                            const lastChild = existingGrid.lastElementChild;
                            const lastCrop = lastChild ? lastChild.getAttribute("data-crop") : null;
                            if (lastCrop) renderedCrops.delete(lastCrop);
                            if (lastChild) lastChild.remove();
                        }}
                    }}
                }}
            }} catch (e) {{}}
        }}, 4000);
    </script>
</body>
</html>
"""


def write_dashboard_files(
    detected_intruder_dir: str | Path,
    system_info: Optional[dict[str, Any]] = None,
    logger: Optional[logging.Logger] = None,
    sync_index: bool = True,
) -> None:
    """Atomically writes live_dashboard.html (and optionally index.html) in detected_intruder_dir."""
    gallery_dir = Path(detected_intruder_dir).resolve()
    gallery_dir.mkdir(parents=True, exist_ok=True)
    html_content = render_live_dashboard_html(gallery_dir, system_info=system_info)

    dash_dest = gallery_dir / "live_dashboard.html"
    temp_dash = gallery_dir / f".tmp_live_dashboard.html_{os.getpid()}_{uuid.uuid4().hex[:8]}.html"
    wrote_dash = False
    try:
        with open(temp_dash, "w", encoding="utf-8") as f:
            f.write(html_content)
        temp_dash.replace(dash_dest)
        wrote_dash = True
    except Exception as exc:
        if logger:
            logger.error("Failed writing live_dashboard.html: %s", exc)
    finally:
        if temp_dash.exists():
            temp_dash.unlink(missing_ok=True)

    if sync_index:
        idx_dest = gallery_dir / "index.html"
        temp_idx = gallery_dir / f".tmp_index.html_{os.getpid()}_{uuid.uuid4().hex[:8]}.html"
        try:
            linked = False
            if wrote_dash and dash_dest.exists():
                try:
                    os.link(dash_dest, temp_idx)
                    linked = True
                except OSError:
                    linked = False
            if not linked:
                with open(temp_idx, "w", encoding="utf-8") as f:
                    f.write(html_content)
            temp_idx.replace(idx_dest)
        except Exception as exc:
            if logger:
                logger.error("Failed writing index.html: %s", exc)
        finally:
            if temp_idx.exists():
                temp_idx.unlink(missing_ok=True)
