"""Main entrypoint for the Jetson + SIYI AI Intrusion Detection & Evidence Capture System."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import signal
import sys
import time
import threading
import uuid
import re
from typing import Any, Optional

# Add repository root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import yaml

from intrusion_system.camera.camera_controller import CameraController
from intrusion_system.camera.siyi_adapter import SiyiAdapter
from intrusion_system.camera.video_source import FramePacket, create_video_source
from intrusion_system.detection.motion_detector import MotionDetector, MotionResult
from intrusion_system.detection.person_detector import create_person_detector
from intrusion_system.detection.temporal_confirmation import ConfirmationState, TemporalConfirmationManager
from intrusion_system.detection.tracker import PersonTracker
from intrusion_system.detection.zone_manager import ZoneDefinition, ZoneManager
from intrusion_system.events.database import EventDatabase
from intrusion_system.events.event_manager import EventManager
from intrusion_system.events.evidence_writer import EvidenceWriter
from intrusion_system.events.retention import RetentionManager
from intrusion_system.events.storage import atomic_json
from intrusion_system.imaging.image_quality import ImageQualityAssessor
from intrusion_system.imaging.low_light import LowLightEnhancer
from intrusion_system.interface.hud_renderer import HudRenderer
from intrusion_system.monitoring.health_monitor import HealthMonitor
from intrusion_system.monitoring.metrics import MetricsTracker
from intrusion_system.monitoring.system_info import build_info_from_app
from intrusion_system.monitoring.watchdog import Watchdog
from intrusion_system.utils.logging_setup import setup_logger
from intrusion_system.utils.validation import validate_config


class IntrusionDetectionApp:
    """Coordinates lifecycle, capture, vision pipeline, camera control, and evidence management."""

    def __init__(self, config_path: str | Path, config_overrides: Optional[dict[str, Any]] = None) -> None:
        self.config_path = Path(config_path).resolve()
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: dict[str, Any] = yaml.safe_load(f)

        if config_overrides:
            for section, subdict in config_overrides.items():
                if isinstance(subdict, dict) and section in self.config:
                    sub = dict(subdict)
                    replace_section = bool(sub.pop("replace", False))
                    if replace_section and section == "camera":
                        preserved = {
                            k: self.config[section][k]
                            for k in (
                                "queue_size",
                                "reconnect_initial_delay_sec",
                                "reconnect_max_delay_sec",
                                "frozen_frame_timeout_sec",
                                "stale_frame_timeout_sec",
                            )
                            if k in self.config[section]
                        }
                        self.config[section] = {**preserved, **sub}
                    else:
                        self.config[section].update(sub)
                else:
                    if isinstance(subdict, dict):
                        sub = dict(subdict)
                        sub.pop("replace", None)
                        self.config[section] = sub
                    else:
                        self.config[section] = subdict

        validate_config(self.config)

        # Logging setup
        sys_cfg = self.config.get("system", {})
        self.logger = setup_logger(
            name="intrusion_system." + uuid.uuid4().hex[:8],
            log_file=sys_cfg.get("log_file", "data/logs/intrusion_system.log"),
            level=sys_cfg.get("log_level", "INFO"),
            max_bytes=sys_cfg.get("max_log_bytes", 10 * 1024 * 1024),
            backup_count=sys_cfg.get("log_backup_count", 5),
        )

        self._running = False
        self._stopped = False
        self._loop_thread = None
        self._recovery_requested = threading.Event()
        self.frame_observer = None
        self.event_observer = None
        self._lora_person_count = 0
        self._lora_drop_streak = 0
        try:
            self._init_components()
        except Exception:
            for handler in list(self.logger.handlers):
                handler.close()
                self.logger.removeHandler(handler)
            raise

    def _init_components(self) -> None:
        self.logger.info("Initializing Intrusion Detection System components...")
        sys_cfg = self.config.get("system", {})

        # 1. Video Source
        self.video_source = create_video_source(self.config, logger=self.logger)

        # 2. Imaging & Low-Light
        img_cfg = self.config.get("imaging", {})
        self.quality_assessor = ImageQualityAssessor(
            min_brightness=img_cfg.get("min_brightness", 30.0),
            max_brightness=img_cfg.get("max_brightness", 235.0),
            min_sharpness=img_cfg.get("min_laplacian_sharpness", 40.0),
            logger=self.logger,
        )
        self.low_light_enhancer = LowLightEnhancer(
            enable_clahe=img_cfg.get("enable_clahe", True),
            clahe_clip_limit=img_cfg.get("clahe_clip_limit", 2.0),
            night_mode_threshold=img_cfg.get("night_mode_threshold_brightness", 45.0),
            adaptive_denoising=img_cfg.get("adaptive_denoising", True),
            logger=self.logger,
        )

        # 3. Motion Detector
        mot_cfg = self.config.get("motion", {})
        self.motion_detector = MotionDetector(
            method=mot_cfg.get("method", "mog2"),
            history=mot_cfg.get("history", 500),
            var_threshold=mot_cfg.get("var_threshold", 25.0),
            detect_shadows=mot_cfg.get("detect_shadows", True),
            min_contour_area=mot_cfg.get("min_contour_area", 800),
            max_contour_area_ratio=mot_cfg.get("max_contour_area_ratio", 0.85),
            vegetation_noise_filter=mot_cfg.get("vegetation_noise_filter", True),
            camera_motion_compensation=mot_cfg.get("camera_motion_compensation", True),
            warmup_frames=mot_cfg.get("warmup_frames", 10),
            logger=self.logger,
        )

        # 4. Person Detector
        self.person_detector = create_person_detector(self.config, logger=self.logger)

        # 5. Tracker & Temporal Confirmation
        trk_cfg = self.config.get("tracking", {})
        self.tracker = PersonTracker(
            min_hits_to_confirm=self.config.get("temporal_confirmation", {}).get("min_consecutive_detections", 3),
            max_age=trk_cfg.get("track_buffer", 30),
            iou_match_threshold=trk_cfg.get("match_thresh", 0.3),
        )

        tc_cfg = self.config.get("temporal_confirmation", {})
        self.temporal_confirmation = TemporalConfirmationManager(
            min_consecutive_detections=tc_cfg.get("min_consecutive_detections", 3),
            min_duration_seconds=tc_cfg.get("min_duration_seconds", 0.5),
            max_coast_seconds=tc_cfg.get("max_coast_seconds", 1.5),
            require_motion_overlap=tc_cfg.get("require_motion_overlap", True),
            require_movement=tc_cfg.get("require_movement", False),
            logger=self.logger,
        )

        # 6. Zones
        zones_cfg = self.config.get("zones", {})
        zone_list = []
        for z in zones_cfg.get("list", []) if zones_cfg.get("enabled", True) else []:
            zone_list.append(
                ZoneDefinition(
                    name=z.get("name", "zone"),
                    polygon=[(pt[0], pt[1]) for pt in z.get("polygon", [])],
                    restricted=z.get("restricted", True),
                    is_exclusion_mask=z.get("is_exclusion_mask", False),
                    min_dwell_time_seconds=z.get("min_dwell_time_seconds", 0.5),
                )
            )
        self.zone_manager = ZoneManager(
            mode=zones_cfg.get("mode", "perimeter_only") if zones_cfg.get("enabled", True) else "general",
            zones=zone_list,
            logger=self.logger,
        )

        # 7. Camera Control & SIYI Adapter
        cc_cfg = self.config.get("camera_control", {})
        cam_cfg = self.config.get("camera", {})
        if cc_cfg.get("enabled", True) and cam_cfg.get("type") == "siyi":
            self.siyi_adapter = SiyiAdapter(
                host=cam_cfg.get("control_host", "192.168.144.25"),
                port=cam_cfg.get("control_port", 37260),
                camera_model=cam_cfg.get("model", "siyi_a8_mini"),
                command_timeout=cc_cfg.get("command_timeout_sec", 1.0),
                logger=self.logger,
            )
        else:
            self.siyi_adapter = None

        self.camera_controller = CameraController(
            siyi_adapter=self.siyi_adapter,
            digital_source=self.video_source if self.siyi_adapter is None else None,
            overview_yaw_deg=cc_cfg.get("overview_yaw_deg", 0.0),
            overview_pitch_deg=cc_cfg.get("overview_pitch_deg", -15.0),
            settle_time_seconds=cc_cfg.get("settle_time_seconds", 1.2),
            rate_limit_sec=cc_cfg.get("rate_limit_interval_sec", 0.4),
            return_to_overview=cc_cfg.get("return_to_overview_after_event", False),
            auto_follow=cc_cfg.get("auto_follow", False),
            logger=self.logger,
        )

        # 8. Storage, Database, & Events
        ev_cfg = self.config.get("events", {})
        cloud_sync_enabled = ev_cfg.get("cloud_sync_enabled", True)
        self.database = EventDatabase(ev_cfg.get("database_path", "data/database/events.db"), logger=self.logger)
        self.evidence_writer = EvidenceWriter(
            base_dir=ev_cfg.get("evidence_dir", "data/events"),
            record_video_clips=ev_cfg.get("record_video_clips", True),
            video_fourcc=ev_cfg.get("video_fourcc", "mp4v"),
            video_fps=cam_cfg.get("fps", 25),
            detected_intruder_dir=ev_cfg.get("detected_intruder_dir", "detected_intruder"),
            cloud_sync_enabled=cloud_sync_enabled,
            logger=self.logger,
            async_dashboard_refresh=True,
        )
        self.evidence_writer.system_info_provider = self.get_system_info

        # Cloud Evidence Uploader (Google Drive background worker)
        self.cloud_uploader = None
        if cloud_sync_enabled:
            try:
                from intrusion_system.events.cloud_uploader import get_cloud_uploader
                remote_base = ev_cfg.get("cloud_remote_base", "gdrive:video_intrusion/Intrusion_Detection_System")
                delete_after = ev_cfg.get("delete_after_upload", True)
                self.cloud_uploader = get_cloud_uploader(remote_base=remote_base, logger=self.logger)
                self.cloud_uploader.delete_after_upload = delete_after
                self.cloud_uploader.start()
            except Exception as cu_err:
                self.logger.warning("Cloud uploader could not initialize: %s", cu_err)

        # LoRa Person Telemetry Transmitter
        self.lora_transmitter = None
        lora_cfg = self.config.get("lora", {})
        if lora_cfg.get("enabled", True):
            try:
                from lora_person_transmitter import get_lora_transmitter
                interval = float(lora_cfg.get("interval_seconds", 3.0))
                lora_kwargs = {
                    key: int(lora_cfg[key])
                    for key in ("pin_sck", "pin_mosi", "pin_miso", "pin_cs", "pin_rst", "frequency_hz")
                    if lora_cfg.get(key) is not None
                }
                self.lora_transmitter = get_lora_transmitter(interval=interval, logger=self.logger, **lora_kwargs)
                self.lora_transmitter.start()
            except Exception as lora_err:
                self.logger.warning("LoRa transmitter could not initialize: %s", lora_err)
        self.retention = RetentionManager(
            database=self.database,
            evidence_dir=ev_cfg.get("evidence_dir", "data/events"),
            max_storage_usage_percent=ev_cfg.get("max_storage_usage_percent", 85.0),
            min_free_space_mb=ev_cfg.get("min_free_space_mb", 2048.0),
            retention_days=ev_cfg.get("retention_days", 14),
            gallery_cleanup=self.evidence_writer.prune_gallery_event,
            logger=self.logger,
            recordings_dir=ev_cfg.get("recordings_dir"),
            max_recordings_mb=ev_cfg.get("max_recordings_mb", 2048.0),
        )
        self.event_manager = EventManager(
            database=self.database,
            evidence_writer=self.evidence_writer,
            retention_manager=self.retention,
            camera_id=sys_cfg.get("device_id", "jetson_node"),
            camera_model=cam_cfg.get("model", "siyi_a8_mini"),
            cooldown_seconds=ev_cfg.get("cooldown_seconds", 5.0),
            pre_event_seconds=ev_cfg.get("pre_event_seconds", 3.0),
            post_event_seconds=ev_cfg.get("post_event_seconds", 5.0),
            fps=cam_cfg.get("fps", 25),
            max_buffer_bytes=int(ev_cfg.get("max_pre_event_memory_mb", 128) * 1024 * 1024),
            max_post_bytes=int(ev_cfg.get("max_post_event_memory_mb", 128) * 1024 * 1024),
            max_active_recordings=ev_cfg.get("max_active_recordings", 4),
            logger=self.logger,
            async_persistence=True,
        )

        # 9. Monitoring & Watchdog
        mon_cfg = self.config.get("monitoring", {})
        self.metrics = MetricsTracker(logger=self.logger)
        self.watchdog = Watchdog(
            timeout_seconds=mon_cfg.get("watchdog_timeout_seconds", 5.0),
            check_interval_seconds=mon_cfg.get("health_check_interval_seconds", 2.0),
            on_timeout=self._handle_watchdog_timeout,
            logger=self.logger,
        )
        self.health_monitor = HealthMonitor(
            video_source=self.video_source,
            retention_manager=self.retention,
            logger=self.logger,
        )

        self.enable_motion_gating = self.config.get("detection", {}).get("enable_motion_gating", False)
        self.motion_enabled = mot_cfg.get("enabled", True)
        self._metrics_export_path = mon_cfg.get("metrics_export_path", "data/diagnostics/metrics.json")
        self._system_info_path = str(Path(self._metrics_export_path).parent / "system_info.json")
        self._last_health_check = 0.0

        # 10. Cyber-Tactical HUD & Live Display
        self.hud_renderer = HudRenderer(node_id=sys_cfg.get("device_id", "SEC-NODE-01"))
        self.enable_display = bool(sys_cfg.get("display", True)) and display_available()
        self._last_detection_timestamp = float("-inf")
        self._static_inference_interval = self.config.get("detection", {}).get("static_inference_interval_sec", 1.0)
        self._health_interval = mon_cfg.get("health_check_interval_seconds", 2.0)
        self._last_system_info_export = 0.0
        self._last_retention_check = 0.0
        self._retention_interval = ev_cfg.get("retention_check_interval_seconds", 3600.0)
        self._frame_count = 0
        self._last_quality_metrics = None
        self.export_system_info()

    def get_system_info(self) -> dict[str, Any]:
        """Returns truthful live metadata for hardware, camera, detector, tracker, and health."""
        return build_info_from_app(self)

    def export_system_info(self) -> None:
        """Atomically writes live system info snapshot for standalone status consumers."""
        try:
            atomic_json(Path(self._system_info_path).resolve(), self.get_system_info())
        except Exception as exc:
            self.logger.debug("Could not export system_info.json: %s", exc)

    def _handle_watchdog_timeout(self, component: str, elapsed: float) -> None:
        self.logger.warning("Watchdog detected stall in component '%s' (%.1fs).", component, elapsed)
        if component != "acquisition" or self.config.get("camera", {}).get("type") in ("file", "synthetic"):
            return
        # A slow inference call must not restart a file or a healthy live producer.
        stats = self.video_source.get_stats()
        last_frame = stats.get("last_frame_timestamp", 0)
        if self.video_source.is_connected() and last_frame and time.time() - last_frame <= self.watchdog.timeout_seconds:
            return
        self._recovery_requested.set()

    def start(self) -> None:
        """Run one application lifecycle; cleanup belongs to the processing thread."""
        if self._running or self._stopped:
            raise RuntimeError("Create a new app instance for each lifecycle")
        self._loop_thread = threading.current_thread()
        self._running = True
        try:
            self.watchdog.start()
            self.watchdog.feed("acquisition")
            self.camera_controller.start()
            if not self.video_source.start():
                raise RuntimeError("Video source could not start")
            self._run_loop()
        finally:
            self._shutdown()

    def stop(self) -> None:
        """Request stop and wait for the processing thread before releasing files."""
        self._running = False
        worker = self._loop_thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=15.0)
            if worker.is_alive():
                self.logger.error("Processing is still stopping; resources remain owned by its thread")
        elif worker is None:
            self._shutdown()

    def _shutdown(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._running = False
        for name, action in (
            ("watchdog", self.watchdog.stop),
            ("video source", self.video_source.stop),
            ("recordings", self.event_manager.close),
            ("camera controller", self.camera_controller.stop),
            ("metrics", lambda: self.metrics.export_json(self._metrics_export_path)),
            ("system info", self.export_system_info),
            ("lora", lambda: self.lora_transmitter.cleanup() if getattr(self, "lora_transmitter", None) else None),
            ("cloud uploader", lambda: self.cloud_uploader.stop() if getattr(self, "cloud_uploader", None) else None),
            ("detector", lambda: self.person_detector.close() if hasattr(getattr(self, "person_detector", None), "close") else None),
        ):
            try:
                action()
            except Exception:
                self.logger.exception("Failed stopping %s", name)
        if self.enable_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                self.logger.exception("Could not close display windows")
        self.logger.info("Surveillance pipeline stopped.")
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)

    @staticmethod
    def _is_person_detection(det: Any) -> bool:
        class_name = str(getattr(det, "class_name", "")).strip().lower()
        if class_name:
            return class_name == "person"
        return str(getattr(det, "threat_category", "")).strip().lower() == "human"

    def _update_lora_person_count(self, detections: list[Any], inference_ran: bool) -> int:
        prev_count = self._lora_person_count
        if inference_ran:
            detected_persons = sum(1 for d in detections if self._is_person_detection(d))
            if detected_persons >= self._lora_person_count:
                self._lora_person_count = detected_persons
                self._lora_drop_streak = 0
            else:
                self._lora_drop_streak += 1
                if self._lora_drop_streak >= 2:
                    self._lora_person_count = detected_persons
                    self._lora_drop_streak = 0
        else:
            self._lora_person_count = 0
            self._lora_drop_streak = 0

        if getattr(self, "lora_transmitter", None) is not None:
            self.lora_transmitter.update_count(self._lora_person_count)
            if self._lora_person_count != prev_count:
                self.logger.info("[LoRa] Persons in frame updated: %02d", self._lora_person_count)
        return self._lora_person_count

    def _reset_lora_person_count(self) -> None:
        if self._lora_person_count != 0 or self._lora_drop_streak != 0:
            self._lora_person_count = 0
            self._lora_drop_streak = 0
            if getattr(self, "lora_transmitter", None) is not None:
                self.lora_transmitter.update_count(0)
                self.logger.info("[LoRa] Persons in frame reset: 00 (no active frame)")

    def _update_health(self) -> None:
        self.metrics.update_source_stats(self.video_source.get_stats())
        now = time.monotonic()
        if now - self._last_health_check >= self._health_interval:
            self._last_health_check = now
            report = self.health_monitor.get_health_report()
            if report.state.value != "HEALTHY":
                self.logger.warning("System health %s: %s %s", report.state.value, report.warnings, report.errors)
            self.metrics.export_json(self._metrics_export_path)
            if now - self._last_system_info_export >= 30.0:
                self._last_system_info_export = now
                self.export_system_info()
        if now - self._last_retention_check >= self._retention_interval:
            self._last_retention_check = now
            self.event_manager.trigger_retention_prune_async()

    def _run_loop(self) -> None:
        exclusion_mask: Optional[np.ndarray] = None
        mask_shape = None
        window_initialized = False
        window_name = "Tactical AI Surveillance — Live Threat Monitor"

        while self._running:
            loop_start = time.perf_counter()
            self.watchdog.feed("main_loop")

            if self._recovery_requested.is_set():
                self._recovery_requested.clear()
                self.video_source.stop()
                if not self.video_source.start():
                    raise RuntimeError("Video source recovery could not restart safely")
            self._update_health()
            # 1. Video Acquisition
            packet = self.video_source.read(timeout=1.0)
            if packet is None:
                self._reset_lora_person_count()
                if getattr(self.video_source, "exhausted", False):
                    break
                continue
            if not self._running:
                break
            if packet.is_frozen or packet.is_corrupted:
                self._reset_lora_person_count()
                self.metrics.record_dropped_frame()
                continue
            cam_cfg = self.config.get("camera", {})
            if cam_cfg.get("type") in ("siyi", "rtsp", "usb", "webcam") and (
                    time.time() - packet.timestamp > cam_cfg.get("stale_frame_timeout_sec", 2.0)):
                self._reset_lora_person_count()
                self.metrics.record_dropped_frame()
                continue

            self.watchdog.feed("acquisition")
            self.metrics.record_frame_acquired()

            frame = packet.image
            h, w = frame.shape[:2]

            # Generate exclusion mask once dimensions are known
            if mask_shape != (h, w):
                exclusion_mask = self.zone_manager.generate_exclusion_mask(w, h)
                mask_shape = (h, w)
                self.motion_detector.reset_background()

            # Buffer frame in circular history
            self.event_manager.buffer_frame(packet.timestamp, frame)

            # 2. Photometric Quality & Low-Light Enhancement (Subsampled for high FPS)
            self._frame_count += 1
            if self._last_quality_metrics is None or (self._frame_count % 15 == 0):
                self._last_quality_metrics = self.quality_assessor.assess(frame)
                self.health_monitor.update_scene_quality(self._last_quality_metrics)
            quality_metrics = self._last_quality_metrics

            enhanced_inference_frame = self.low_light_enhancer.enhance_for_inference(frame, quality_metrics)

            # 3. Motion Detection
            motion_res = (self.motion_detector.detect(frame, exclusion_mask=exclusion_mask)
                          if self.motion_enabled else MotionResult(False, 0.0, [], np.zeros((h, w), np.uint8)))

            # 4. Person Detection
            detections = []
            inf_ms = 0.0

            # On low-power platforms like Jetson Nano, motion gating bypasses deep inference when scene is static
            should_run_detection = True
            if self.enable_motion_gating and not motion_res.has_motion:
                should_run_detection = bool(self.tracker.active_tracks) or (
                    packet.timestamp - self._last_detection_timestamp >= self._static_inference_interval
                )

            if should_run_detection:
                det_res = self.person_detector.detect(enhanced_inference_frame, motion_rois=motion_res.rois)
                detections = det_res.detections
                inf_ms = det_res.inference_ms
                self._last_detection_timestamp = packet.timestamp
                self.health_monitor.update_inference_activity()
            else:
                self.health_monitor.update_inference_activity(skipped=True)

            self._update_lora_person_count(detections, should_run_detection)

            # 5. Tracking
            tracks = self.tracker.update(detections, timestamp=packet.timestamp)

            # 6. Temporal Confirmation
            candidates = self.temporal_confirmation.update(
                tracks=tracks,
                motion_result=motion_res,
                timestamp=packet.timestamp,
            )

            self.zone_manager.retain_tracks({t.track_id for t in tracks})

            # 7. Intrusion Zone Evaluation & Auto-Zoom Evidence Capture
            for cand in candidates:
                if cand.state == ConfirmationState.PERSON_CONFIRMED:
                    zone_events = self.zone_manager.evaluate_target(
                        candidate=cand,
                        frame_width=w,
                        frame_height=h,
                        timestamp=packet.timestamp,
                    )
                    for z_evt in zone_events:
                        if z_evt.is_intrusion:
                            # Trigger evidence capture (gimbal stays under manual arrow-key control)
                            evt_id = self.event_manager.trigger_intrusion_event(
                                candidate=cand,
                                zone_event=z_evt,
                                current_frame=frame,
                                camera_controller=self.camera_controller,
                                image_metrics={
                                    "brightness": quality_metrics.brightness,
                                    "contrast": quality_metrics.contrast,
                                    "sharpness": quality_metrics.sharpness,
                                },
                                motion_score=motion_res.motion_score,
                            )
                            if evt_id:
                                self.temporal_confirmation.mark_evidence_captured(cand.track_id, evt_id)
                                self.metrics.record_event_triggered()
                                if self.event_observer is not None:
                                    self.event_observer(evt_id, packet, cand, z_evt)
                                self.hud_renderer.notify_snapshot(f"{cand.threat_category.upper()}: {cand.class_name.upper()}")
                                if self.enable_display:
                                    print('\a', end='', flush=True)
                            else:
                                self.zone_manager.retry_alert(cand.track_id, z_evt.zone_name)

            self._last_motion_score = motion_res.motion_score

            # Record loop performance (including replay output and source waiting)
            total_elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
            self.metrics.record_frame_processed(inf_ms, total_elapsed_ms, inference_ran=should_run_detection)

            # 8. Single-Pass Live Tactical HUD Rendering
            hud_frame = None
            if self.enable_display or self.frame_observer is not None:
                fps = self.metrics.get_current_fps()
                if fps <= 0:
                    fps = 1000.0 / total_elapsed_ms if total_elapsed_ms > 0 else 30.0
                is_threat_alert = any(
                    c.state in (ConfirmationState.PERSON_CONFIRMED, ConfirmationState.EVIDENCE_CAPTURED)
                    for c in candidates
                )
                hud_frame = self.hud_renderer.render(
                    frame=frame,
                    tracks=tracks,
                    detections=detections,
                    zones=self.zone_manager.zones,
                    motion_score=motion_res.motion_score,
                    fps=fps,
                    latency_ms=total_elapsed_ms,
                    is_threat_alert=is_threat_alert,
                    zoom_level=self.camera_controller.get_zoom_level(),
                )

            # Pass rendered frame directly to frame_observer (eliminates redundant HUD rendering)
            if self.frame_observer is not None:
                try:
                    self.frame_observer(packet, tracks, detections, candidates, hud_frame)
                except TypeError:
                    self.frame_observer(packet, tracks, detections, candidates)

            if self.enable_display and hud_frame is not None:
                try:
                    if not window_initialized:
                        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                        # Automatically sized for 1080p screens with centered placement
                        cv2.resizeWindow(window_name, 1440, 810)
                        cv2.moveWindow(window_name, 140, 60)
                        window_initialized = True

                    cv2.imshow(window_name, hud_frame)
                    raw_key = cv2.waitKeyEx(1)
                except (cv2.error, Exception) as exc:
                    self.logger.warning("Display error (X11 unavailable?): %s. Continuing in headless mode.", exc)
                    self.enable_display = False
                    raw_key = -1
                if raw_key != -1:
                    # Arrow key detection across Qt, X11, and Windows OpenCV backends:
                    # Left:  Qt 0x1000012, X11 65361 (0xFF51), Win 0x250000 / 2424832
                    # Up:    Qt 0x1000013, X11 65362 (0xFF52), Win 0x260000 / 2490368
                    # Right: Qt 0x1000014, X11 65363 (0xFF53), Win 0x270000 / 2555904
                    # Down:  Qt 0x1000015, X11 65364 (0xFF54), Win 0x280000 / 2621440
                    is_left = raw_key in (0x1000012, 16777234, 65361, 0xFF51, 2424832, 0x250000)
                    is_up = raw_key in (0x1000013, 16777235, 65362, 0xFF52, 2490368, 0x260000)
                    is_right = raw_key in (0x1000014, 16777236, 65363, 0xFF53, 2555904, 0x270000)
                    is_down = raw_key in (0x1000015, 16777237, 65364, 0xFF54, 2621440, 0x280000)

                    # Secondary IJKL control (I=Up, K=Down, J=Left, L=Right)
                    if not (is_left or is_up or is_right or is_down):
                        k_char = chr(raw_key & 0xFF).lower() if 0 <= (raw_key & 0xFF) < 256 else ""
                        if k_char == 'j':
                            is_left = True
                        elif k_char == 'i':
                            is_up = True
                        elif k_char == 'l':
                            is_right = True
                        elif k_char == 'k':
                            is_down = True

                    has_siyi = self.siyi_adapter is not None
                    if is_left:
                        yaw, pitch = self.camera_controller.manual_nudge(delta_yaw=-5.0, delta_pitch=0.0)
                        if has_siyi:
                            self.hud_renderer.notify_gimbal(f"PAN LEFT (-5°) [YAW: {yaw:+.1f}°, PITCH: {pitch:+.1f}°]")
                        else:
                            zs = self.camera_controller.get_zoom_status()
                            self.hud_renderer.notify_gimbal(
                                f"ROI LEFT [{zs['pan_x']:+.1f}, {zs['pan_y']:+.1f}] @ {zs['zoom_level']:.1f}×"
                                if zs["zoom_level"] > 1.001 else "WIDE 1.0× (ZOOM IN TO PAN ROI)"
                            )
                    elif is_right:
                        yaw, pitch = self.camera_controller.manual_nudge(delta_yaw=+5.0, delta_pitch=0.0)
                        if has_siyi:
                            self.hud_renderer.notify_gimbal(f"PAN RIGHT (+5°) [YAW: {yaw:+.1f}°, PITCH: {pitch:+.1f}°]")
                        else:
                            zs = self.camera_controller.get_zoom_status()
                            self.hud_renderer.notify_gimbal(
                                f"ROI RIGHT [{zs['pan_x']:+.1f}, {zs['pan_y']:+.1f}] @ {zs['zoom_level']:.1f}×"
                                if zs["zoom_level"] > 1.001 else "WIDE 1.0× (ZOOM IN TO PAN ROI)"
                            )
                    elif is_up:
                        yaw, pitch = self.camera_controller.manual_nudge(delta_yaw=0.0, delta_pitch=+5.0)
                        if has_siyi:
                            self.hud_renderer.notify_gimbal(f"TILT UP (+5°) [YAW: {yaw:+.1f}°, PITCH: {pitch:+.1f}°]")
                        else:
                            zs = self.camera_controller.get_zoom_status()
                            self.hud_renderer.notify_gimbal(
                                f"ROI UP [{zs['pan_x']:+.1f}, {zs['pan_y']:+.1f}] @ {zs['zoom_level']:.1f}×"
                                if zs["zoom_level"] > 1.001 else "WIDE 1.0× (ZOOM IN TO PAN ROI)"
                            )
                    elif is_down:
                        yaw, pitch = self.camera_controller.manual_nudge(delta_yaw=0.0, delta_pitch=-5.0)
                        if has_siyi:
                            self.hud_renderer.notify_gimbal(f"TILT DOWN (-5°) [YAW: {yaw:+.1f}°, PITCH: {pitch:+.1f}°]")
                        else:
                            zs = self.camera_controller.get_zoom_status()
                            self.hud_renderer.notify_gimbal(
                                f"ROI DOWN [{zs['pan_x']:+.1f}, {zs['pan_y']:+.1f}] @ {zs['zoom_level']:.1f}×"
                                if zs["zoom_level"] > 1.001 else "WIDE 1.0× (ZOOM IN TO PAN ROI)"
                            )
                    else:
                        key = raw_key & 0xFF
                        if key in (ord('q'), ord('Q'), 27):  # ESC
                            self.logger.info("User requested exit via GUI.")
                            self._running = False
                            break
                        elif key in (ord('s'), ord('S')):
                            # Instant manual snapshot
                            best_bbox = detections[0].bbox if detections else None
                            cat = detections[0].threat_category if detections else "snapshot"
                            cls = detections[0].class_name if detections else "manual"
                            c_path, o_path = self.evidence_writer.save_instant_capture(
                                frame=frame,
                                bbox=best_bbox,
                                threat_category=cat,
                                class_name=cls,
                                confidence=detections[0].confidence if detections else 1.0,
                            )
                            self.hud_renderer.notify_snapshot(f"SNAPSHOT SAVED: {cls.upper()}")
                        elif key in (ord('c'), ord('C'), 32):  # 'c' or Space to recenter
                            yaw, pitch = self.camera_controller.center_gimbal()
                            if has_siyi:
                                self.hud_renderer.notify_gimbal(f"RECENTERED [YAW: {yaw:+.1f}°, PITCH: {pitch:+.1f}°]")
                            else:
                                self.hud_renderer.notify_gimbal(f"ROI CENTERED @ {self.camera_controller.get_zoom_level():.1f}×")
                        elif key in (ord('+'), ord('=')):
                            lvl = self.camera_controller.manual_zoom_in(step=0.2)
                            self.hud_renderer.notify_gimbal(
                                f"ZOOM: {lvl:.1f}× [AUTO-FOCUSED]" if has_siyi else f"DIGITAL ZOOM: {lvl:.1f}×"
                            )
                        elif key in (ord('-'), ord('_')):
                            lvl = self.camera_controller.manual_zoom_out(step=0.2)
                            self.hud_renderer.notify_gimbal(
                                f"ZOOM: {lvl:.1f}× [AUTO-FOCUSED]" if has_siyi else f"DIGITAL ZOOM: {lvl:.1f}×"
                            )
                        elif key in (ord('0'),):
                            lvl = self.camera_controller.reset_zoom()
                            self.hud_renderer.notify_gimbal(f"ZOOM RESET: {lvl:.1f}× (WIDE)")
                        elif key in (ord('f'), ord('F')):
                            af_ok = has_siyi or self.camera_controller.get_zoom_status().get("autofocus_supported", False)
                            if af_ok:
                                self.camera_controller.manual_autofocus()
                                self.hud_renderer.notify_gimbal("AUTOFOCUS TRIGGERED")
                            else:
                                self.hud_renderer.notify_gimbal("FOCUS N/A (FIXED LENS)")
                        elif key in (ord('['), ord('{')):
                            af_ok = has_siyi or self.camera_controller.get_zoom_status().get("autofocus_supported", False)
                            if af_ok:
                                self.camera_controller.manual_focus_near()
                                self.hud_renderer.notify_gimbal("FOCUS: NEAR (-)")
                            else:
                                self.hud_renderer.notify_gimbal("FOCUS N/A (FIXED LENS)")
                        elif key in (ord(']'), ord('}')):
                            af_ok = has_siyi or self.camera_controller.get_zoom_status().get("autofocus_supported", False)
                            if af_ok:
                                self.camera_controller.manual_focus_far()
                                self.hud_renderer.notify_gimbal("FOCUS: FAR (+)")
                            else:
                                self.hud_renderer.notify_gimbal("FOCUS N/A (FIXED LENS)")
                        elif key in (ord('z'), ord('Z')):
                            self.hud_renderer.show_zones = not self.hud_renderer.show_zones
                        elif key in (ord('h'), ord('H')):
                            self.hud_renderer.show_hud = not self.hud_renderer.show_hud


def display_available() -> bool:
    platform_display = os.name == "nt" or sys.platform == "darwin" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return platform_display and not re.search(r"GUI:\s+(NONE|NO)\b", cv2.getBuildInformation())


def _build_cli_overrides(args: argparse.Namespace) -> dict[str, Any]:
    from urllib.parse import urlparse

    overrides: dict[str, Any] = {}
    if getattr(args, "siyi", False):
        rtsp_url = args.source or "rtsp://192.168.144.25:8554/main.264"
        parsed_host = urlparse(rtsp_url if "://" in rtsp_url else f"rtsp://{rtsp_url}").hostname or "192.168.144.25"
        overrides["camera"] = {
            "type": "siyi",
            "model": "siyi_a8_mini",
            "source": rtsp_url,
            "control_host": parsed_host,
            "control_port": 37260,
            "width": 1280,
            "height": 720,
            "fps": 25,
            "replace": True,
        }
    elif getattr(args, "pi", False):
        cam_pi: dict[str, Any] = {
            "type": "csi",
            "model": "imx708",
            "source": "libcamera",
            "backend": "auto",
            "sensor_id": getattr(args, "sensor_id", 0),
            "width": 1280,
            "height": 720,
            "fps": 25,
            "replace": True,
        }
        if getattr(args, "flip", None) is not None:
            cam_pi["flip_method"] = args.flip
        overrides["camera"] = cam_pi

    if args.cam is not None:
        overrides["camera"] = {"type": "usb", "source": args.cam, "replace": True}

    if args.source and not getattr(args, "siyi", False):
        cam_ov = overrides.get("camera", {})
        cam_ov["source"] = args.source
        if args.source.endswith((".mp4", ".avi", ".mkv")):
            cam_ov["type"] = "file"
        elif args.source == "synthetic":
            cam_ov["type"] = "synthetic"
        elif args.source.isdigit():
            cam_ov["type"] = "usb"
            cam_ov["source"] = int(args.source)
        elif args.source.startswith(("rtsp://", "rtsps://")):
            cam_ov["type"] = "rtsp"
        overrides["camera"] = cam_ov

    if args.model:
        overrides["detection"] = {"model_path": args.model}
    return overrides


def main() -> None:
    default_cfg = "config/config_pi5.yaml" if Path("config/config_pi5.yaml").is_file() else "config/config.yaml"
    parser = argparse.ArgumentParser(description="Edge AI + SIYI / Pi CSI Intrusion Detection System")
    parser.add_argument("--config", default=default_cfg, help="Path to YAML configuration")
    parser.add_argument("--siyi", action="store_true", help="Use SIYI A8 mini RTSP PTZ camera")
    parser.add_argument("--pi", action="store_true", help="Use Raspberry Pi CSI Camera (libcamera)")
    parser.add_argument("--sensor-id", type=int, default=0, help="CSI port index when using --pi (0 or 1)")
    parser.add_argument("--flip", type=int, default=None, help="CSI flip method when using --pi (0, 2, 4, 6)")
    parser.add_argument("--source", help="Override camera video source (e.g. rtsp://..., file.mp4, synthetic, 0)")
    parser.add_argument("--cam", type=int, default=None, help="Laptop webcam device index (e.g. 0)")
    parser.add_argument("--gui", action="store_true", default=None, help="Force GUI display on screen")
    parser.add_argument("--headless", action="store_true", default=False, help="Run headless without GUI display")
    parser.add_argument("--model", help="YOLO model path override (e.g. yolo11n_ncnn_model or yolo11n.pt)")
    args = parser.parse_args()

    if args.pi and args.siyi:
        parser.error("Cannot specify both --pi and --siyi at the same time.")

    overrides = _build_cli_overrides(args)

    app = IntrusionDetectionApp(config_path=args.config, config_overrides=overrides)

    if args.headless:
        app.enable_display = False
    elif args.gui:
        app.enable_display = display_available()

    # Register OS signal handlers for graceful shutdown
    def _sig_handler(sig, frame):
        print(f"\nReceived termination signal ({sig}). Shutting down gracefully...")
        app.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        app.start()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        app.logger.critical("Fatal exception in main loop: %s", exc, exc_info=True)
        sys.exit(1)
    finally:
        app.stop()


if __name__ == "__main__":
    main()
