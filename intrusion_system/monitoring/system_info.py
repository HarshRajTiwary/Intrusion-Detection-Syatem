"""Truthful runtime introspection of hardware, camera, detector, tracker, and health state."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import time
from typing import Any, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SYSTEM_INFO_PATH = REPO_ROOT / "data" / "diagnostics" / "system_info.json"

_CAMERA_LABELS = {
    "siyi_a8_mini": "SIYI A8 mini PTZ Gimbal",
    "siyi_zr10": "SIYI ZR10 Hybrid Zoom Gimbal",
    "siyi_zr30": "SIYI ZR30 Hybrid Zoom Gimbal",
    "siyi_zt30": "SIYI ZT30 Optical/Thermal Gimbal",
    "imx708": "Raspberry Pi Camera Module 3 (Sony IMX708 CSI)",
    "imx219": "Raspberry Pi Camera Module 2 (Sony IMX219 CSI)",
    "imx477": "Raspberry Pi HQ Camera (Sony IMX477 CSI)",
    "imx296": "Raspberry Pi Global Shutter Camera (Sony IMX296 CSI)",
}

_BACKEND_LABELS = {
    "hailo": "Hailo-10H NPU",
    "hailo_npu": "Hailo-10H NPU",
    "hef": "Hailo-10H NPU",
    "tensorrt_fp16": "TensorRT FP16",
    "ultralytics_yolo": "Ultralytics YOLO (PyTorch)",
    "ncnn": "NCNN (ARM CPU)",
    "onnx": "ONNX Runtime (CPU)",
    "opencv_hog": "OpenCV HOG+SVM (CPU)",
    "mock": "Mock Detector",
}


def parse_model_metadata(model_path: Optional[str], backend: Optional[str] = None) -> dict[str, Any]:
    """Derives truthful model family, name, and precision from the actual loaded model path."""
    raw_path = str(model_path or "").strip()
    filename = Path(raw_path).name if raw_path else ""
    lower = filename.lower()
    b_lower = str(backend or "").strip().lower()

    if b_lower == "mock" or lower == "mock":
        return {
            "model_name": "Mock Detector",
            "model_family": "Mock",
            "precision": "N/A",
            "model_file": filename or "mock",
            "backend_label": _BACKEND_LABELS["mock"],
        }

    if b_lower in ("opencv_hog", "hog") or lower == "builtin_hog":
        return {
            "model_name": "OpenCV HOG+SVM",
            "model_family": "HOG",
            "precision": "CPU",
            "model_file": filename or "builtin_hog",
            "backend_label": _BACKEND_LABELS["opencv_hog"],
        }

    # Parse YOLO version/variant directly from filename (e.g. yolo11n_416_fp16.engine, yolov8n.pt)
    model_name = Path(raw_path).stem if raw_path else "Unknown"
    model_family = "YOLO"
    m11 = re.search(r"yolo(v?)11([nsmlx])?", lower)
    m_ver = re.search(r"yolov?(\d+)([nsmlx])?", lower)
    if m11:
        variant = m11.group(2) or ""
        model_name = f"YOLO11{variant}"
        model_family = "YOLO11"
    elif m_ver:
        ver = m_ver.group(1)
        variant = m_ver.group(2) or ""
        model_name = f"YOLOv{ver}{variant}"
        model_family = f"YOLOv{ver}"

    if lower.endswith(".hef") or b_lower in ("hailo", "hailo_npu", "hef"):
        precision = "INT8 (HEF)"
    elif "fp16" in lower or b_lower == "tensorrt_fp16":
        precision = "FP16"
    elif "int8" in lower:
        precision = "INT8"
    elif "ncnn" in lower or b_lower == "ncnn":
        precision = "FP16/FP32"
    elif lower.endswith((".pt", ".onnx")) or b_lower == "ultralytics_yolo":
        precision = "FP32"
    elif lower.endswith(".engine"):
        precision = "TensorRT"
    else:
        precision = "Unknown"

    if lower.endswith(".hef") and b_lower in ("", "auto", "hailo", "hailo_npu", "hef"):
        backend_label = "Hailo-8/8L NPU" if ("_h8" in lower) else _BACKEND_LABELS["hailo"]
    elif lower.endswith(".engine") and b_lower in ("", "auto", "tensorrt", "trt"):
        backend_label = _BACKEND_LABELS["tensorrt_fp16"]
    elif ("ncnn" in lower) and b_lower in ("", "auto", "yolo", "pytorch", "ultralytics_yolo", "ncnn"):
        backend_label = _BACKEND_LABELS["ncnn"]
    elif lower.endswith(".onnx") and b_lower in ("", "auto", "yolo", "pytorch", "ultralytics_yolo", "onnx"):
        backend_label = _BACKEND_LABELS["onnx"]
    elif lower.endswith(".pt") and b_lower in ("", "auto", "yolo", "pytorch"):
        backend_label = _BACKEND_LABELS["ultralytics_yolo"]
    else:
        backend_label = _BACKEND_LABELS.get(b_lower, backend or "Unknown")

    return {
        "model_name": model_name,
        "model_family": model_family,
        "precision": precision,
        "model_file": filename or "Unknown",
        "backend_label": backend_label,
    }


def describe_camera(
    camera_cfg: dict[str, Any],
    video_stats: Optional[dict[str, Any]] = None,
    siyi_connected: Optional[bool] = None,
    zoom_status: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Produces truthful camera hardware, stream, gimbal, and zoom capability metadata."""
    cam_type = str(camera_cfg.get("type", "unknown")).lower()
    cam_model = str(camera_cfg.get("model", "")).strip()
    source = camera_cfg.get("source", "")
    width = int(camera_cfg.get("width", 1280) or 1280)
    height = int(camera_cfg.get("height", 720) or 720)
    fps = camera_cfg.get("fps", 25)

    gimbal_supported = False
    zoom_supported = False
    zoom_mode = "none"
    max_zoom_level = 1.0
    autofocus_supported = False
    digital_pan_supported = False

    if cam_type in ("csi", "picam", "pi", "nvargus", "imx708", "libcamera", "picamera2", "rpicam"):
        model_key = (cam_model or "imx708").lower()
        label = _CAMERA_LABELS.get(model_key, f"MIPI CSI Camera ({cam_model or 'CSI'})")
        sensor_id = camera_cfg.get("sensor_id", 0)
        stats_backend = (video_stats or {}).get("backend")
        is_jetson = Path("/etc/nv_tegra_release").is_file()
        if cam_type == "nvargus" or str(source).lower() == "nvarguscamerasrc" or (
            is_jetson and cam_type not in ("libcamera", "picamera2", "rpicam") and str(source).lower() not in ("libcamera", "picamera2", "rpicam")
        ):
            source_display = f"nvarguscamerasrc (sensor-id={sensor_id})"
        else:
            backend_desc = stats_backend or str(camera_cfg.get("backend") or "libcamera")
            source_display = f"{backend_desc} (CAM{sensor_id})"
        zoom_supported = True
        zoom_mode = "digital_roi"
        max_zoom_level = 6.0
        digital_pan_supported = True
        autofocus_supported = bool((video_stats or {}).get("autofocus_supported", False))
    elif cam_type == "siyi":
        model_key = (cam_model or "siyi_a8_mini").lower()
        label = _CAMERA_LABELS.get(model_key, f"SIYI Camera ({cam_model or 'siyi'})")
        source_display = str(source or "rtsp://192.168.144.25:8554/main.264")
        gimbal_supported = True
        zoom_supported = True
        zoom_mode = "optical" if model_key in ("siyi_zr10", "siyi_zr30") else "digital"
        max_zoom_level = 6.0
        autofocus_supported = True
    elif cam_type == "rtsp":
        label = "RTSP Network Camera"
        source_display = str(source)
        zoom_supported = True
        zoom_mode = "digital_roi"
        max_zoom_level = 6.0
        digital_pan_supported = True
    elif cam_type in ("usb", "webcam"):
        label = f"USB / V4L2 Camera (index {source})"
        source_display = f"/dev/video{source}" if str(source).isdigit() else str(source)
        zoom_supported = True
        zoom_mode = "digital_roi"
        max_zoom_level = 6.0
        digital_pan_supported = True
    elif cam_type == "file":
        label = f"Video File Replay ({Path(str(source)).name})"
        source_display = str(source)
    elif cam_type == "synthetic":
        label = "Synthetic Simulation Source"
        source_display = "synthetic"
        zoom_supported = True
        zoom_mode = "digital_roi"
        max_zoom_level = 6.0
        digital_pan_supported = True
    else:
        label = cam_model or cam_type or "Unknown"
        source_display = str(source)

    stats = video_stats or {}
    zinfo = zoom_status or {}
    if zinfo.get("mode") and zinfo.get("mode") != "none":
        zoom_supported = True
        zoom_mode = str(zinfo["mode"])
        max_zoom_level = float(zinfo.get("max_zoom_level", max_zoom_level) or 6.0)
        if "autofocus_supported" in zinfo:
            autofocus_supported = bool(zinfo["autofocus_supported"])
    zoom_level = float(zinfo.get("zoom_level", stats.get("digital_zoom", 1.0)) or 1.0)
    pan_x = float(zinfo.get("pan_x", stats.get("digital_pan_x", 0.0)) or 0.0)
    pan_y = float(zinfo.get("pan_y", stats.get("digital_pan_y", 0.0)) or 0.0)

    return {
        "type": cam_type,
        "model": cam_model or cam_type,
        "label": label,
        "source": source_display,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
        "target_fps": fps,
        "connected": stats.get("connected"),
        "frame_id": stats.get("frame_id", 0),
        "dropped_frames": stats.get("dropped_frames", 0),
        "reconnect_count": stats.get("reconnect_count", 0),
        "gimbal_supported": gimbal_supported,
        "zoom_supported": zoom_supported,
        "zoom_mode": zoom_mode,
        "zoom_level": round(zoom_level, 2),
        "max_zoom_level": max_zoom_level,
        "pan_x": round(pan_x, 3),
        "pan_y": round(pan_y, 3),
        "digital_pan_supported": digital_pan_supported,
        "autofocus_supported": autofocus_supported,
        "siyi_control_connected": siyi_connected if gimbal_supported else False,
    }


def describe_tracker(tracking_cfg: dict[str, Any]) -> dict[str, Any]:
    """Produces truthful tracker algorithm metadata."""
    tracker_type = str(tracking_cfg.get("tracker_type", "iou_centroid"))
    label = "IoU + Centroid Velocity" if tracker_type == "iou_centroid" else tracker_type
    return {
        "type": tracker_type,
        "label": label,
        "match_thresh": tracking_cfg.get("match_thresh", 0.3),
        "track_buffer": tracking_cfg.get("track_buffer", 30),
    }


def read_hardware_telemetry() -> dict[str, Any]:
    """Reads live host hardware, OS, memory, and thermal sensor metrics from sysfs/proc."""
    device_model = platform.node() or "Linux Host"
    model_file = Path("/proc/device-tree/model")
    if model_file.is_file():
        try:
            raw_model = model_file.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore").strip()
            if raw_model:
                device_model = raw_model
        except OSError:
            pass

    l4t_release = None
    tegra_file = Path("/etc/nv_tegra_release")
    if tegra_file.is_file():
        try:
            line = tegra_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
            rel_m = re.search(r"R(\d+).*?REVISION:\s*([\d.]+)", line)
            if rel_m:
                l4t_release = f"L4T R{rel_m.group(1)}.{rel_m.group(2)}"
            else:
                l4t_release = line.strip("# ").strip()
        except Exception:
            pass

    ram_total_mb = None
    ram_avail_mb = None
    ram_used_mb = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            vals = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    num = parts[1].strip().split()[0]
                    if num.isdigit():
                        vals[parts[0].strip()] = int(num)
            if "MemTotal" in vals:
                ram_total_mb = round(vals["MemTotal"] / 1024.0)
            if "MemAvailable" in vals:
                ram_avail_mb = round(vals["MemAvailable"] / 1024.0)
                if ram_total_mb is not None:
                    ram_used_mb = max(0, ram_total_mb - ram_avail_mb)
        except Exception:
            pass

    uptime_sec = None
    uptime_file = Path("/proc/uptime")
    if uptime_file.is_file():
        try:
            uptime_sec = int(float(uptime_file.read_text(encoding="utf-8").split()[0]))
        except Exception:
            pass

    temperatures_c: dict[str, float] = {}
    thermal_dir = Path("/sys/class/thermal")
    if thermal_dir.is_dir():
        try:
            for zone in sorted(thermal_dir.glob("thermal_zone*")):
                type_f = zone / "type"
                temp_f = zone / "temp"
                if type_f.is_file() and temp_f.is_file():
                    ztype = type_f.read_text(encoding="utf-8", errors="ignore").strip()
                    raw_t = temp_f.read_text(encoding="utf-8", errors="ignore").strip()
                    if ztype and raw_t.lstrip("-").isdigit():
                        temperatures_c[ztype] = round(int(raw_t) / 1000.0, 1)
        except Exception:
            pass

    primary_temp_c = None
    for preferred in ("cpu-thermal", "GPU-therm", "CPU-therm", "thermal-fan-est", "AO-therm"):
        if preferred in temperatures_c:
            primary_temp_c = temperatures_c[preferred]
            break
    if primary_temp_c is None and temperatures_c:
        primary_temp_c = next(iter(temperatures_c.values()))

    load_avg = None
    if hasattr(os, "getloadavg"):
        try:
            load_avg = [round(x, 2) for x in os.getloadavg()]
        except OSError:
            pass

    return {
        "device_model": device_model,
        "l4t_release": l4t_release,
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "load_avg": load_avg,
        "ram_total_mb": ram_total_mb,
        "ram_used_mb": ram_used_mb,
        "ram_avail_mb": ram_avail_mb,
        "uptime_sec": uptime_sec,
        "temperatures_c": temperatures_c,
        "primary_temp_c": primary_temp_c,
        "hailo_npu": Path("/dev/hailo0").exists(),
    }


def _pid_alive(pid: Optional[int]) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _load_yaml_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def build_info_from_app(app: Any) -> dict[str, Any]:
    """Collects live, truthful system info directly from a running IntrusionDetectionApp instance."""
    cfg = getattr(app, "config", {}) or {}
    det_cfg = cfg.get("detection", {})
    cam_cfg = cfg.get("camera", {})
    trk_cfg = cfg.get("tracking", {})
    sys_cfg = cfg.get("system", {})
    ev_cfg = cfg.get("events", {})
    lora_cfg = cfg.get("lora", {})
    zones_cfg = cfg.get("zones", {})

    det_info = {}
    if getattr(app, "person_detector", None) is not None:
        try:
            det_info = app.person_detector.get_info() or {}
        except Exception:
            det_info = {}

    model_path = det_info.get("model_path") or det_cfg.get("model_path")
    backend = det_info.get("backend") or det_cfg.get("detector_backend")
    parsed_model = parse_model_metadata(model_path, backend)

    detector_block = {
        "model_name": det_info.get("model_name") or parsed_model["model_name"],
        "model_family": det_info.get("model_family") or parsed_model["model_family"],
        "precision": det_info.get("precision") or parsed_model["precision"],
        "model_path": str(model_path or parsed_model["model_file"]),
        "model_file": parsed_model["model_file"],
        "backend": str(backend or "unknown"),
        "backend_label": det_info.get("backend_label") or parsed_model["backend_label"],
        "device": str(det_info.get("device") or det_cfg.get("device", "auto")),
        "imgsz": det_info.get("imgsz") or det_cfg.get("imgsz"),
        "input_shape": det_info.get("input_shape"),
        "confidence_threshold": det_info.get("confidence", det_cfg.get("confidence_threshold")),
        "nms_iou_threshold": det_info.get("nms_iou", det_cfg.get("nms_iou_threshold")),
        "target_classes": det_info.get("target_classes", det_cfg.get("target_classes", ["person"])),
        "motion_gating": bool(det_cfg.get("enable_motion_gating", False)),
        "max_motion_slices": det_info.get("max_motion_slices", det_cfg.get("max_motion_slices", 0)),
    }

    vid_stats = None
    if getattr(app, "video_source", None) is not None:
        try:
            vid_stats = app.video_source.get_stats()
        except Exception:
            vid_stats = None

    siyi_connected = None
    if getattr(app, "siyi_adapter", None) is not None:
        try:
            if hasattr(app.siyi_adapter, "get_camera_status"):
                siyi_connected = bool(app.siyi_adapter.get_camera_status().connected)
            else:
                siyi_connected = bool(getattr(app.siyi_adapter, "_connected", False))
        except Exception:
            siyi_connected = None

    zoom_status = None
    ctrl = getattr(app, "camera_controller", None)
    if ctrl is not None and hasattr(ctrl, "get_zoom_status"):
        try:
            zoom_status = ctrl.get_zoom_status()
        except Exception:
            zoom_status = None
    elif getattr(app, "video_source", None) is not None and hasattr(app.video_source, "get_digital_zoom_status"):
        try:
            zoom_status = app.video_source.get_digital_zoom_status()
        except Exception:
            zoom_status = None

    camera_block = describe_camera(
        cam_cfg,
        video_stats=vid_stats,
        siyi_connected=siyi_connected,
        zoom_status=zoom_status,
    )
    tracker_block = describe_tracker(trk_cfg)

    metrics_block: dict[str, Any] = {}
    if getattr(app, "metrics", None) is not None:
        try:
            snap = app.metrics.compute_snapshot()
            metrics_block = {
                "fps_acquisition": snap.fps_acquisition,
                "fps_processing": snap.fps_processing,
                "avg_inference_ms": snap.avg_inference_ms,
                "avg_pipeline_ms": snap.avg_pipeline_ms,
                "total_frames_processed": snap.total_frames_processed,
                "dropped_frames": snap.dropped_frames,
                "total_intrusion_events": snap.total_intrusion_events,
                "reconnect_count": snap.reconnect_count,
                "inference_calls": snap.inference_calls,
                "inference_skipped_frames": snap.inference_skipped_frames,
            }
        except Exception:
            metrics_block = {}

    health_block: dict[str, Any] = {}
    if getattr(app, "health_monitor", None) is not None:
        try:
            rep = app.health_monitor.get_health_report()
            health_block = {
                "state": rep.state.value,
                "scene_quality": rep.scene_quality,
                "storage_free_mb": rep.storage_free_mb,
                "storage_used_pct": rep.storage_used_pct,
                "warnings": list(rep.warnings),
                "errors": list(rep.errors),
            }
        except Exception:
            health_block = {}

    lora_tx = getattr(app, "lora_transmitter", None)
    cloud_up = getattr(app, "cloud_uploader", None)
    subsystems = {
        "lora": {
            "enabled": bool(lora_cfg.get("enabled", False)),
            "hardware_ready": bool(getattr(lora_tx, "is_ready", False)) if lora_tx else False,
            "frequency_mhz": round(float(lora_cfg.get("frequency_hz", 433000000)) / 1e6, 1),
            "broadcast_count": int(getattr(lora_tx, "latest_count", 0)) if lora_tx else 0,
        },
        "cloud_sync": {
            "enabled": bool(ev_cfg.get("cloud_sync_enabled", False)),
            "active": bool(cloud_up is not None and cloud_up._running.is_set()),
            "remote": ev_cfg.get("cloud_remote_base") if ev_cfg.get("cloud_sync_enabled", False) else None,
            "queue_size": int(cloud_up._queue.qsize()) if cloud_up is not None else 0,
        },
        "zones": {
            "enabled": bool(zones_cfg.get("enabled", True)),
            "mode": zones_cfg.get("mode", "general"),
            "count": len(zones_cfg.get("list", [])),
        },
    }

    is_running = bool(getattr(app, "_running", False))
    return {
        "server_mode": "live_pipeline" if is_running else "pipeline_initialized",
        "pipeline_running": is_running,
        "pid": os.getpid(),
        "device_id": sys_cfg.get("device_id", "jetson_node"),
        "config_path": str(getattr(app, "config_path", "")),
        "metrics_path": str(getattr(app, "_metrics_export_path", "")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timestamp_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": read_hardware_telemetry(),
        "camera": camera_block,
        "detector": detector_block,
        "tracker": tracker_block,
        "metrics": metrics_block,
        "health": health_block,
        "subsystems": subsystems,
    }


def build_info_from_startup(startup_cfg: dict[str, Any]) -> dict[str, Any]:
    """Builds truthful standby info before IntrusionDetectionApp finishes initializing."""
    cfg_path = Path(startup_cfg.get("config_path", "config/config_tensorrt.yaml"))
    if not cfg_path.is_absolute():
        cfg_path = (REPO_ROOT / cfg_path).resolve()
    cfg = _load_yaml_safe(cfg_path)

    cam_type = startup_cfg.get("camera_type") or cfg.get("camera", {}).get("type", "siyi")
    cam_cfg = dict(cfg.get("camera", {}))
    if cam_type == "pi":
        default_src = "nvarguscamerasrc" if Path("/etc/nv_tegra_release").is_file() else "libcamera"
        cam_cfg.update({"type": "csi", "model": cam_cfg.get("model", "imx708"), "source": default_src, "width": 1280, "height": 720, "fps": 25})
    elif cam_type == "siyi":
        cam_cfg.update({"type": "siyi", "model": "siyi_a8_mini"})
        if startup_cfg.get("camera_source"):
            cam_cfg["source"] = startup_cfg["camera_source"]

    det_cfg = dict(cfg.get("detection", {}))
    model_path = startup_cfg.get("engine_path") or det_cfg.get("model_path")
    imgsz = startup_cfg.get("imgsz") or det_cfg.get("imgsz")
    parsed_model = parse_model_metadata(model_path, det_cfg.get("detector_backend"))

    return {
        "server_mode": "standby",
        "pipeline_running": False,
        "pid": os.getpid(),
        "device_id": cfg.get("system", {}).get("device_id", "jetson_node"),
        "config_path": str(cfg_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timestamp_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": read_hardware_telemetry(),
        "camera": describe_camera(cam_cfg),
        "detector": {
            "model_name": parsed_model["model_name"],
            "model_family": parsed_model["model_family"],
            "precision": parsed_model["precision"],
            "model_path": str(model_path or parsed_model["model_file"]),
            "model_file": parsed_model["model_file"],
            "backend": str(det_cfg.get("detector_backend", "auto")),
            "backend_label": parsed_model["backend_label"],
            "device": str(det_cfg.get("device", "auto")),
            "imgsz": imgsz,
            "confidence_threshold": det_cfg.get("confidence_threshold", 0.35),
            "nms_iou_threshold": det_cfg.get("nms_iou_threshold", 0.45),
            "target_classes": det_cfg.get("target_classes", ["person"]),
            "motion_gating": bool(det_cfg.get("enable_motion_gating", True)),
        },
        "tracker": describe_tracker(cfg.get("tracking", {})),
        "metrics": {},
        "health": {"state": "STANDBY", "scene_quality": "WAITING_FOR_CAMERA", "warnings": [], "errors": []},
        "subsystems": {
            "lora": {"enabled": bool(cfg.get("lora", {}).get("enabled", False)), "hardware_ready": False},
            "cloud_sync": {"enabled": bool(cfg.get("events", {}).get("cloud_sync_enabled", False)), "active": False},
        },
    }


def build_standalone_info(
    system_info_path: Optional[Path] = None,
    config_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Builds truthful status when dashboard runs standalone or inspects saved diagnostics."""
    info_file = Path(system_info_path) if system_info_path else DEFAULT_SYSTEM_INFO_PATH
    saved: dict[str, Any] = {}
    if info_file.is_file():
        try:
            saved = json.loads(info_file.read_text(encoding="utf-8"))
        except Exception:
            saved = {}

    if saved:
        saved_pid = saved.get("pid")
        ts_utc = saved.get("timestamp_utc")
        fresh = False
        if ts_utc:
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(ts_utc)).total_seconds()
                fresh = age < 30.0
            except Exception:
                fresh = False
        alive = _pid_alive(saved_pid) and fresh
        saved["pipeline_running"] = bool(alive and saved.get("pipeline_running", False))
        saved["server_mode"] = "external_pipeline" if saved["pipeline_running"] else "standalone_gallery"
        saved["hardware"] = read_hardware_telemetry()
        saved["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        saved["timestamp_local"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # Refresh metrics from exported metrics file if present
        mpath = saved.get("metrics_path")
        if mpath and Path(mpath).is_file():
            try:
                saved["metrics"] = json.loads(Path(mpath).read_text(encoding="utf-8"))
            except Exception:
                pass
        if not saved["pipeline_running"]:
            saved.setdefault("health", {})["state"] = "OFFLINE"
        return saved

    # No diagnostics snapshot yet: fall back to repo config files truthfully
    candidates = [config_path] if config_path else [REPO_ROOT / "config/config_tensorrt.yaml", REPO_ROOT / "config/config.yaml"]
    cfg = {}
    chosen_cfg = ""
    for cand in candidates:
        if cand and Path(cand).is_file():
            cfg = _load_yaml_safe(Path(cand))
            chosen_cfg = str(cand)
            break

    det_cfg = cfg.get("detection", {})
    model_path = det_cfg.get("model_path")
    parsed_model = parse_model_metadata(model_path, det_cfg.get("detector_backend"))

    return {
        "server_mode": "standalone_gallery",
        "pipeline_running": False,
        "pid": None,
        "device_id": cfg.get("system", {}).get("device_id", "jetson_node"),
        "config_path": chosen_cfg,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "timestamp_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": read_hardware_telemetry(),
        "camera": describe_camera(cfg.get("camera", {})) if cfg else {
            "type": "unknown", "label": "Standalone Gallery (No Active Pipeline)", "resolution": "N/A",
            "target_fps": None, "connected": False, "gimbal_supported": False,
        },
        "detector": {
            "model_name": parsed_model["model_name"],
            "model_family": parsed_model["model_family"],
            "precision": parsed_model["precision"],
            "model_path": str(model_path or parsed_model["model_file"]),
            "model_file": parsed_model["model_file"],
            "backend": str(det_cfg.get("detector_backend", "unknown")),
            "backend_label": parsed_model["backend_label"],
            "device": str(det_cfg.get("device", "auto")),
            "imgsz": det_cfg.get("imgsz"),
            "confidence_threshold": det_cfg.get("confidence_threshold"),
            "target_classes": det_cfg.get("target_classes", []),
            "motion_gating": bool(det_cfg.get("enable_motion_gating", False)),
        },
        "tracker": describe_tracker(cfg.get("tracking", {})),
        "metrics": {},
        "health": {"state": "OFFLINE", "scene_quality": "NO_ACTIVE_PIPELINE", "warnings": [], "errors": []},
        "subsystems": {},
    }
