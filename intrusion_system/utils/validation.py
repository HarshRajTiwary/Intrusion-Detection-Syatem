"""Configuration and environment validation for fail-fast startup."""

from __future__ import annotations

import os
import math
import uuid
from pathlib import Path
from typing import Any


class ConfigValidationError(ValueError):
    """Raised when configuration parameters are invalid or unsafe."""
    pass


def validate_polygon(polygon: list[list[float]], zone_name: str) -> None:
    """Validates that a zone polygon is valid and coordinates are normalized [0.0, 1.0]."""
    if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
        raise ConfigValidationError(f"Zone '{zone_name}' polygon must contain at least 3 vertices.")
    for idx, vertex in enumerate(polygon):
        if not isinstance(vertex, (list, tuple)) or len(vertex) != 2:
            raise ConfigValidationError(f"Zone '{zone_name}' vertex #{idx} {vertex} must have [x, y] coordinates.")
        x, y = vertex
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vertex)
                or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)):
            raise ConfigValidationError(
                f"Zone '{zone_name}' vertex #{idx} [{x}, {y}] must be normalized between 0.0 and 1.0."
            )


def check_directory_writable(path: str | Path) -> None:
    """Verifies that a directory exists or can be created, and is writable."""
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    test_file = p / f".write_test_{uuid.uuid4().hex}"
    try:
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink()
    except Exception as exc:
        raise ConfigValidationError(f"Directory '{p}' is not writable: {exc}") from exc


def validate_config(cfg: dict[str, Any]) -> None:
    """Thoroughly checks the top-level configuration structure and values."""
    if not isinstance(cfg, dict):
        raise ConfigValidationError("Configuration must be a mapping")
    required_sections = ["camera", "detection", "motion", "tracking", "temporal_confirmation", "events"]
    for section in required_sections:
        if section not in cfg:
            raise ConfigValidationError(f"Missing mandatory configuration section: '{section}'")
    for section, value in cfg.items():
        if not isinstance(value, dict):
            raise ConfigValidationError(f"Section '{section}' must be a mapping")
    for section, keys in {
        "system": ("display",), "camera": ("loop", "real_time"),
        "detection": ("allow_hog_fallback", "enable_motion_gating"),
        "motion": ("enabled", "detect_shadows", "vegetation_noise_filter", "camera_motion_compensation"),
        "temporal_confirmation": ("require_motion_overlap", "require_movement"),
        "events": ("record_video_clips",), "zones": ("enabled",), "camera_control": ("enabled", "auto_follow", "return_to_overview_after_event"),
    }.items():
        for key in keys:
            value = cfg.get(section, {}).get(key, False)
            if not isinstance(value, bool):
                raise ConfigValidationError(f"{section}.{key} must be true or false, without quotes")

    def number(section, key, default, minimum=0, maximum=None, integer=False, positive=False):
        value = cfg.get(section, {}).get(key, default)
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or value < minimum or (positive and value == minimum)
                or (maximum is not None and value > maximum) or (integer and not isinstance(value, int))):
            raise ConfigValidationError(f"Invalid {section}.{key}: {value!r}")

    def choice(section, key, default, allowed):
        if cfg.get(section, {}).get(key, default) not in allowed:
            raise ConfigValidationError(f"{section}.{key} must be one of {', '.join(allowed)}")

    choice("camera", "type", "siyi", ("siyi", "rtsp", "usb", "webcam", "file", "synthetic", "csi", "picam", "pi", "nvargus", "imx708", "libcamera", "picamera2", "rpicam"))
    choice("detection", "detector_backend", "auto", ("auto", "hailo", "hailo_npu", "hef", "pytorch", "yolo", "opencv_hog", "hog", "mock"))
    choice("motion", "method", "mog2", ("mog2", "knn"))
    choice("tracking", "tracker_type", "iou_centroid", ("iou_centroid",))
    choice("zones", "mode", "perimeter_only", ("general", "perimeter_only"))
    for key, default in (("fps", 25), ("width", 1280), ("height", 720), ("queue_size", 4),
                         ("frozen_frame_timeout_sec", 3), ("reconnect_initial_delay_sec", 1),
                         ("reconnect_max_delay_sec", 30)):
        number("camera", key, default, positive=True, integer=key in ("width", "height", "queue_size"))
    for key in ("confidence_threshold", "nms_iou_threshold"):
        number("detection", key, .35, maximum=1, positive=True)
    number("detection", "imgsz", 640, minimum=32, integer=True)
    number("camera", "start_frame", 0, integer=True)
    number("camera", "decoder_threads", 0, integer=True, maximum=32)
    number("camera", "stale_frame_timeout_sec", 2, positive=True)
    number("detection", "max_motion_slices", 4, maximum=16, integer=True)
    number("detection", "static_inference_interval_sec", 1, positive=True)
    classes = cfg["detection"].get("target_classes", ["person"])
    if not isinstance(classes, list) or not classes or any(not isinstance(c, str) or not c.strip() for c in classes):
        raise ConfigValidationError("detection.target_classes must be a nonempty list of class names")
    number("motion", "warmup_frames", 10, integer=True)
    number("motion", "history", 500, minimum=1, integer=True)
    number("motion", "min_contour_area", 800, positive=True)
    number("motion", "max_contour_area_ratio", .85, maximum=1, positive=True)
    number("tracking", "track_buffer", 30, integer=True)
    number("tracking", "match_thresh", .3, maximum=1, positive=True)
    number("temporal_confirmation", "min_consecutive_detections", 3, minimum=1, integer=True)
    number("temporal_confirmation", "min_duration_seconds", .5)
    number("temporal_confirmation", "max_coast_seconds", 1.5, positive=True)
    for key, default in (("pre_event_seconds", 3), ("post_event_seconds", 5), ("cooldown_seconds", 3),
                         ("max_pre_event_memory_mb", 128), ("max_post_event_memory_mb", 128),
                         ("min_free_space_mb", 2048), ("retention_days", 14)):
        number("events", key, default)
    number("events", "max_storage_usage_percent", 85, maximum=100, positive=True)
    number("events", "max_active_recordings", 4, integer=True)
    number("events", "retention_check_interval_seconds", 3600, positive=True)
    for key, default in (("watchdog_timeout_seconds", 5), ("health_check_interval_seconds", 2)):
        number("monitoring", key, default, positive=True)
    if "lora" in cfg:
        lora_enabled = cfg["lora"].get("enabled", True)
        if not isinstance(lora_enabled, bool):
            raise ConfigValidationError("lora.enabled must be true or false, without quotes")
        number("lora", "interval_seconds", 3.0, positive=True)
        number("lora", "frequency_hz", 433000000, positive=True)
        for pin_key in ("pin_sck", "pin_mosi", "pin_miso", "pin_cs", "pin_rst"):
            if cfg["lora"].get(pin_key) is not None:
                number("lora", pin_key, 1, minimum=1, maximum=40, integer=True)
    if cfg["motion"].get("enabled", True) is False and (
            cfg["detection"].get("enable_motion_gating", False)
            or cfg["temporal_confirmation"].get("require_motion_overlap", True)):
        raise ConfigValidationError("Disabling motion requires motion gating and motion overlap to be disabled")
    fourcc = cfg["events"].get("video_fourcc", "mp4v")
    if not isinstance(fourcc, str) or len(fourcc) != 4:
        raise ConfigValidationError("events.video_fourcc must contain four characters")

    # Zones validation
    zones = cfg.get("zones", {})
    if zones.get("enabled", True) and "list" in zones:
        names = set()
        for z in zones["list"]:
            name = z.get("name", "unnamed")
            if not isinstance(name, str) or not name or name in names:
                raise ConfigValidationError("Zone names must be nonempty and unique")
            names.add(name)
            poly = z.get("polygon", [])
            validate_polygon(poly, name)
            dwell = z.get("min_dwell_time_seconds", .5)
            if not isinstance(dwell, (int, float)) or not math.isfinite(dwell) or dwell < 0:
                raise ConfigValidationError(f"Zone '{name}' has invalid dwell time")

    # Storage paths check
    ev = cfg["events"]
    storage_root = ev.get("storage_root", "data")
    check_directory_writable(storage_root)
    if "evidence_dir" in ev:
        check_directory_writable(ev["evidence_dir"])
    if "database_path" in ev:
        db_parent = Path(ev["database_path"]).parent
        check_directory_writable(db_parent)
    if "detected_intruder_dir" in ev:
        check_directory_writable(ev["detected_intruder_dir"])
