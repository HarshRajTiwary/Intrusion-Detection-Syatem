#!/usr/bin/env python3
"""Unified Executable for Live SIYI Camera AI Intrusion Detection & Tactical Surveillance.

Features:
- Live SIYI Camera RTSP Feed Ingestion (1280x720 @ 25 FPS)
- NVIDIA Jetson Tegra X1 GPU Acceleration via TensorRT FP16
- Real-time Cyber-Tactical HUD (tracking, bounding boxes, target badges, telemetry)
- Simultaneous Live Tactical Video Recording (saved to data/recordings/)
- Instant Evidence Capture & Auto Date-Wise Organization (detected_intruder/<YYYY-MM-DD>/)
- Built-in Live Web Threat Dashboard (http://localhost:8080 / http://<jetson-ip>:8080)
- Optional Auto-Upload to Google Drive on session exit
- Optional Auto-Shutdown on session exit
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
import logging
import os
from pathlib import Path
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Callable, Optional
from urllib.parse import urlparse
import yaml

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

os.environ["OPENBLAS_CORETYPE"] = "ARMV8"

import cv2
import numpy as np
from intrusion_system.main import IntrusionDetectionApp, display_available
from intrusion_system.camera.video_source import is_jetson_platform, is_raspberry_pi_platform
from intrusion_system.detection.temporal_confirmation import ConfirmationState
from intrusion_system.monitoring.system_info import parse_model_metadata


def _default_config_path() -> str:
    if is_jetson_platform() and (REPO_ROOT / "config/config_tensorrt.yaml").is_file():
        return "config/config_tensorrt.yaml"
    if (REPO_ROOT / "config/config_pi5.yaml").is_file():
        return "config/config_pi5.yaml"
    return "config/config.yaml"


def _default_model_path() -> str:
    if is_jetson_platform():
        for cand in ("yolo11n_416_fp16.engine", "yolo11n_fp16.engine", "yolo11n.pt", "yolov8n.pt"):
            if (REPO_ROOT / cand).exists():
                return cand
        return "yolo11n.pt"
    if Path("/dev/hailo0").exists() and importlib.util.find_spec("hailo_platform") is not None:
        for cand in (
            REPO_ROOT / "models" / "yolov11m_h10.hef",
            Path("/usr/share/hailo-models/yolov11m_h10.hef"),
            REPO_ROOT / "models" / "yolov8m_h10.hef",
            Path("/usr/share/hailo-models/yolov8m_h10.hef"),
        ):
            if cand.exists():
                try:
                    return str(cand.relative_to(REPO_ROOT))
                except ValueError:
                    return str(cand)
    if (REPO_ROOT / "yolo11n_ncnn_model").is_dir() and importlib.util.find_spec("ncnn") is not None:
        return "yolo11n_ncnn_model"
    if (REPO_ROOT / "yolo11n.onnx").is_file() and importlib.util.find_spec("onnxruntime") is not None:
        return "yolo11n.onnx"
    for cand in ("yolo11n.pt", "yolov8n.pt", "models/yolov8n.pt"):
        if (REPO_ROOT / cand).exists():
            return cand
    return "yolo11n.pt"


def _probe_pi_csi_camera(sensor_id: int = 0) -> tuple[bool, str]:
    """Probes CSI camera availability for both Raspberry Pi (libcamera) and Jetson (Argus)."""
    if is_jetson_platform():
        ok = Path("/dev/video0").exists()
        return ok, "/dev/video0" if ok else "Waiting for /dev/video0"

    try:
        from picamera2 import Picamera2
        cams = Picamera2.global_camera_info()
        if cams and sensor_id < len(cams):
            model = cams[sensor_id].get("Model", "CSI Camera")
            return True, f"Picamera2 CAM{sensor_id} ({model})"
        if cams:
            return False, f"Picamera2 found {len(cams)} camera(s), but CAM{sensor_id} index is absent"
    except Exception:
        pass

    for tool in ("rpicam-hello", "libcamera-hello"):
        exe = shutil.which(tool)
        if exe:
            try:
                proc = subprocess.run([exe, "--list-cameras"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=5.0)
                out = proc.stdout or ""
                if "no cameras available" not in out.lower() and re.search(rf"^\s*{sensor_id}\s*:", out, re.MULTILINE):
                    return True, f"{tool} CAM{sensor_id}"
                if "no cameras available" not in out.lower() and re.search(r"^\s*\d+\s*:", out, re.MULTILINE):
                    return False, f"{tool} detected cameras, but CAM{sensor_id} not listed"
                return False, f"{tool}: no cameras available"
            except Exception:
                pass

    if shutil.which("gst-launch-1.0"):
        return True, "GStreamer libcamerasrc (unverified)"
    return False, "No picamera2 or rpicam-hello tool found"


class AsyncVideoWriter:
    """Decoupled non-blocking video encoder worker with rolling segment rotation and disk safety."""

    def __init__(
        self,
        filename: str,
        fourcc: int,
        fps: float,
        frame_size: tuple[int, int],
        max_queue: int = 75,
        segment_seconds: float = 0.0,
        recordings_dir: Optional[Path] = None,
        prefix: str = "live",
        on_segment_finalized: Optional[Callable[[Path], None]] = None,
        can_write_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.fourcc = fourcc
        self.fps = fps
        self.frame_size = frame_size
        self.segment_seconds = max(0.0, float(segment_seconds))
        self.recordings_dir = Path(recordings_dir).resolve() if recordings_dir else Path(filename).resolve().parent
        self.prefix = prefix
        self.on_segment_finalized = on_segment_finalized
        self.can_write_fn = can_write_fn

        self._lock = threading.RLock()
        self._segment_start = time.monotonic()
        self._segment_frames = 0
        self._last_space_check = 0.0
        self._paused_low_disk = False
        self.final_path: Optional[Path] = None

        if self.segment_seconds > 0.0:
            self.partial_path, self.target_final_path = self._next_segment_paths()
        else:
            self.partial_path = Path(filename).resolve()
            self.target_final_path = self.partial_path
        self.filename = str(self.partial_path)

        self._writer: Optional[cv2.VideoWriter] = self._open_writer(self.partial_path)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_queue)
        self._running = threading.Event()
        self._running.set()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="AsyncVideoWriter")
        self._thread.start()

    def _next_segment_paths(self) -> tuple[Path, Path]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        final_p = self.recordings_dir / f"{self.prefix}_{ts}.mp4"
        partial_p = final_p.with_name(f".{final_p.stem}.partial.mp4")
        return partial_p, final_p

    def _open_writer(self, path: Path) -> Optional[cv2.VideoWriter]:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), self.fourcc, self.fps, self.frame_size)
        if not writer.isOpened():
            writer.release()
            return None
        self._segment_start = time.monotonic()
        self._segment_frames = 0
        return writer

    def _finalize_current_segment(self) -> Optional[Path]:
        writer = self._writer
        self._writer = None
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass

        finalized: Optional[Path] = None
        if self.partial_path.exists():
            if self._segment_frames > 0 and self.partial_path.stat().st_size > 128:
                if self.partial_path != self.target_final_path:
                    self.partial_path.replace(self.target_final_path)
                finalized = self.target_final_path
                self.final_path = finalized
            elif self.partial_path != self.target_final_path:
                self.partial_path.unlink(missing_ok=True)

        if finalized is not None and self.on_segment_finalized is not None:
            try:
                self.on_segment_finalized(finalized)
            except Exception:
                pass
        return finalized

    def active_partial_path(self) -> Optional[Path]:
        with self._lock:
            return self.partial_path if self._writer is not None else None

    def _worker(self) -> None:
        while self._running.is_set() or not self._queue.empty():
            try:
                frame = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue

            try:
                now = time.monotonic()
                if self.can_write_fn is not None and (now - self._last_space_check) >= 15.0:
                    self._last_space_check = now
                    allowed = bool(self.can_write_fn())
                    if not allowed and not self._paused_low_disk:
                        self._paused_low_disk = True
                        with self._lock:
                            self._finalize_current_segment()
                    elif allowed and self._paused_low_disk:
                        self._paused_low_disk = False

                if self._paused_low_disk:
                    continue

                with self._lock:
                    if self._writer is None and self.segment_seconds > 0.0:
                        self.partial_path, self.target_final_path = self._next_segment_paths()
                        self.filename = str(self.partial_path)
                        self._writer = self._open_writer(self.partial_path)

                    if self._writer is not None:
                        self._writer.write(frame)
                        self._segment_frames += 1
                        if self.segment_seconds > 0.0 and (now - self._segment_start) >= self.segment_seconds:
                            self._finalize_current_segment()
                            self.partial_path, self.target_final_path = self._next_segment_paths()
                            self.filename = str(self.partial_path)
                            self._writer = self._open_writer(self.partial_path)
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def write(self, frame: np.ndarray) -> None:
        if not self._running.is_set() or self._paused_low_disk:
            return
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            pass

    def isOpened(self) -> bool:
        with self._lock:
            return self._writer is not None and self._writer.isOpened()

    def release(self) -> Optional[Path]:
        self._running.clear()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        with self._lock:
            return self._finalize_current_segment()


def get_ip_address() -> str:
    """Find local network IP address."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def get_tailscale_ip() -> Optional[str]:
    """Returns the active Tailscale IPv4 address if Tailscale is connected."""
    ts_ip = get_interface_ipv4("tailscale0")
    if ts_ip:
        return ts_ip
    ts_bin = shutil.which("tailscale")
    if ts_bin:
        try:
            res = subprocess.run([ts_bin, "ip", "-4"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=2.0)
            for line in (res.stdout or "").splitlines():
                candidate = line.strip()
                if re.match(r"^\d+\.\d+\.\d+\.\d+$", candidate):
                    return candidate
        except Exception:
            pass
    return None


def _extract_rtsp_host(camera_source: str, default: str = "192.168.144.25") -> str:
    """Extracts the target host/IP from an RTSP URL, falling back to default."""
    raw = str(camera_source or "").strip()
    if not raw:
        return default
    parsed = urlparse(raw if "://" in raw else f"rtsp://{raw}")
    return parsed.hostname or default


def _detect_ethernet_interface(target_host: Optional[str] = None) -> str:
    """Finds the Ethernet interface used to reach target_host (eth0, end0, etc.)."""
    if target_host:
        try:
            res = subprocess.run(
                ["ip", "-4", "route", "get", target_host],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2.0,
            )
            m = re.search(r"\bdev\s+(\S+)", res.stdout or "")
            if m and not m.group(1).startswith(("wl", "lo")):
                return m.group(1)
        except Exception:
            pass

    net_dir = Path("/sys/class/net")
    if net_dir.is_dir():
        candidates = sorted(
            p.name for p in net_dir.iterdir()
            if p.name.startswith(("eth", "end", "en"))
        )
        for iface in candidates:
            if check_ethernet_link(iface):
                return iface
        if candidates:
            return candidates[0]
    return "eth0"


def check_ethernet_link(interface: str = "eth0") -> bool:
    carrier_path = Path(f"/sys/class/net/{interface}/carrier")
    if not carrier_path.exists():
        return False
    try:
        return carrier_path.read_text(encoding="ascii").strip() == "1"
    except OSError:
        return False


def get_interface_ipv4(interface: str = "eth0") -> Optional[str]:
    """Retrieves current IPv4 address assigned to network interface."""
    try:
        res = subprocess.run(["ip", "-4", "addr", "show", "dev", interface],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=2.0)
        m = re.search(r"inet\s+(\d+\.\d+\.\d+\.\d+)", res.stdout)
        if m:
            return m.group(1)
    except Exception:
        pass
    return None


def ping_camera(host: str = "192.168.144.25") -> bool:
    try:
        ret = subprocess.run(["ping", "-c", "1", "-W", "1", host],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return ret.returncode == 0
    except Exception:
        return False


def start_dashboard_thread(port: int = 8080, host: str = "0.0.0.0") -> None:
    """Launches the lightweight web dashboard in a daemon thread."""
    def _run():
        try:
            from scripts.serve_dashboard import run_server
            run_server(port=port, directory=REPO_ROOT / "detected_intruder", host=host)
        except Exception as e:
            print(f"[!] Web Dashboard notice: {e}")

    t = threading.Thread(target=_run, daemon=True)
    t.start()


def sync_to_google_drive(remote_folder: str = "video_intrusion/Intrusion_Detection_System") -> bool:
    """Syncs code, evidence photos, recordings, and databases to Google Drive."""
    print("\n" + "=" * 75)
    print(" ☁️  UPLOADING SESSION TO GOOGLE DRIVE...")
    print("=" * 75)
    rclone_bin = shutil.which("rclone") or str(Path.home() / ".local/bin/rclone")
    if not os.path.exists(rclone_bin):
        print(f"[!] rclone binary not found at {rclone_bin}. Skipping Google Drive upload.")
        return False

    cmd = [
        rclone_bin, "copy", str(REPO_ROOT), f"gdrive:{remote_folder}",
        "-L",
        "--exclude", ".venv/**",
        "--exclude", ".venv_py36_backup/**",
        "--exclude", ".pytest_cache/**",
        "--exclude", ".git/**",
        "--exclude", "*.partial.mp4",
        "--transfers", "4",
        "--checkers", "8",
        "--stats", "10s",
    ]
    try:
        proc = subprocess.run(cmd)
        if proc.returncode == 0:
            print("[+] Google Drive upload completed successfully!")
            return True
        else:
            print(f"[!] Google Drive upload exited with code {proc.returncode}")
            return False
    except Exception as exc:
        print(f"[!] Error during Google Drive upload: {exc}")
        return False


def run_siyi_surveillance(
    config_path: Optional[str] = None,
    camera_source: str = "rtsp://192.168.144.25:8554/main.264",
    camera_type: str = "siyi",
    engine_path: Optional[str] = None,
    imgsz: int = 416,
    gui: bool = True,
    wait_for_link: bool = True,
    record: bool = True,
    record_out: Optional[str] = None,
    dashboard: bool = True,
    dashboard_port: int = 8080,
    upload_on_exit: bool = False,
    shutdown_on_exit: bool = False,
    sensor_id: int = 0,
    flip_method: Optional[int] = None,
):
    config_path = config_path or _default_config_path()
    engine_path = engine_path or _default_model_path()
    jetson_host = is_jetson_platform()
    pi_host = is_raspberry_pi_platform()
    host_label = "JETSON NANO" if jetson_host else ("RASPBERRY PI 5" if pi_host else "EDGE AI")

    local_ip = get_ip_address()
    tailscale_ip = get_tailscale_ip()
    banner_width = 75
    print("=" * banner_width)
    if camera_type == "pi":
        print(f" {host_label} + PI CSI CAMERA INTRUSION DETECTION & SURVEILLANCE")
        print("=" * banner_width)
        print(f" Target Camera   : Raspberry Pi CSI Camera (CAM{sensor_id})")
        if jetson_host:
            print(" Video Pipeline  : NVIDIA Tegra Hardware ISP (nvarguscamerasrc 720p@30fps)")
        else:
            print(" Video Pipeline  : libcamera / Picamera2 / rpicam-vid (720p@25fps)")
    else:
        siyi_host = _extract_rtsp_host(camera_source)
        print(f" {host_label} + SIYI AI INTRUSION DETECTION & TACTICAL SURVEILLANCE")
        print("=" * banner_width)
        print(f" Target Camera   : SIYI A8 mini PTZ Gimbal Camera ({camera_source})")
        print(f" Video Pipeline  : Low-Latency RTSP Stream over Ethernet ({siyi_host})")
    _forced_backend = (
        "hailo"
        if str(engine_path).lower().endswith(".hef")
        else ("tensorrt_fp16" if str(engine_path).endswith(".engine") else "auto")
    )
    model_meta = parse_model_metadata(engine_path, _forced_backend)
    if str(engine_path).lower().endswith(".hef") and imgsz == 416:
        imgsz = 640
    print(f" Detection Model : {model_meta['model_name']} ({model_meta['model_file']} | {model_meta['backend_label']})")
    print(f" Tracker Engine  : IoU + Centroid Velocity (iou_centroid)")
    print(f" Inference Res   : {imgsz}x{imgsz} (Optimized Real-Time)")
    print(f" Live Recording  : {'ENABLED' if record else 'DISABLED'}")
    print(f" Evidence Folder : detected_intruder/<YYYY-MM-DD>/")
    ts_suffix = f"  or  http://{tailscale_ip}:{dashboard_port}/ (Tailscale)" if tailscale_ip else ""
    print(f" Web Dashboard   : http://localhost:{dashboard_port}/  or  http://{local_ip}:{dashboard_port}/{ts_suffix}")
    print(f" Auto-Upload     : {'ENABLED' if upload_on_exit else 'DISABLED'}")
    print(f" Auto-Shutdown   : {'ENABLED' if shutdown_on_exit else 'DISABLED'}")
    print("=" * banner_width)

    # Clean up duplicate/stale background instance of this script if present
    cur_pid = os.getpid()
    try:
        res = subprocess.run(["pgrep", "-f", "run_siyi_live.py"], stdout=subprocess.PIPE, text=True, timeout=1.0)
        for p_str in res.stdout.strip().split():
            if p_str.strip().isdigit():
                p = int(p_str.strip())
                if p != cur_pid:
                    try:
                        os.kill(p, 15)  # SIGTERM
                    except OSError:
                        pass
    except Exception:
        pass

    # 1. Start Live Web Dashboard IMMEDIATELY (Server online on boot)
    if dashboard:
        try:
            from scripts.serve_dashboard import set_startup_config
            set_startup_config({
                "camera_type": camera_type,
                "camera_source": camera_source,
                "engine_path": engine_path,
                "imgsz": imgsz,
                "config_path": config_path,
                "port": dashboard_port,
            })
        except Exception:
            pass
        start_dashboard_thread(port=dashboard_port)
        print(f"[+] Live Web Threat Dashboard ONLINE at http://localhost:{dashboard_port}/  or  http://{local_ip}:{dashboard_port}/{ts_suffix}", flush=True)

    # 2. Hardware & Network Diagnostics
    if camera_type == "pi":
        check_count = 0
        cam_ok, cam_detail = _probe_pi_csi_camera(sensor_id)
        while not cam_ok:
            check_count += 1
            if check_count == 1:
                print(f"\n[!] Raspberry Pi CSI Camera CAM{sensor_id} not currently detected ({cam_detail}).", flush=True)
                print(f"    Web Dashboard is active and waiting at http://{local_ip}:{dashboard_port}/", flush=True)
                print(f"    Ensure ribbon cable is securely connected to CSI CAM{sensor_id} port (gold contacts facing board/correct orientation).", flush=True)
                print(f"    Waiting for CSI camera CAM{sensor_id}...", flush=True)
            elif check_count % 15 == 0:
                print(f"[*] Still waiting for CSI CAM{sensor_id} ({cam_detail})... ({check_count * 2}s elapsed)", flush=True)
            if not wait_for_link:
                break
            time.sleep(2.0)
            cam_ok, cam_detail = _probe_pi_csi_camera(sensor_id)
        if cam_ok:
            print(f"[+] Raspberry Pi CSI Camera READY: {cam_detail}", flush=True)
    else:
        siyi_host = _extract_rtsp_host(camera_source)
        eth_iface = _detect_ethernet_interface(siyi_host)
        if not ping_camera(siyi_host) and not check_ethernet_link(eth_iface):
            print(f"\n[!] Ethernet link on '{eth_iface}' is currently DOWN.")
            print("    Ensure the SIYI camera RJ45 cable is connected and powered (12V-24V).")
            if wait_for_link:
                print("    Waiting for camera link (Press Ctrl+C to abort)...", flush=True)
                while not check_ethernet_link(eth_iface) and not ping_camera(siyi_host):
                    time.sleep(1.0)
                    eth_iface = _detect_ethernet_interface(siyi_host)
                print(f"[+] Physical carrier DETECTED on {eth_iface}!", flush=True)

        print(f"[*] Probing SIYI camera connectivity at {siyi_host}...", flush=True)
        attempts = 0
        max_attempts = 45
        while not ping_camera(siyi_host):
            attempts += 1
            eth_ip = get_interface_ipv4(eth_iface)
            if not eth_ip:
                status_hint = f"waiting for {eth_iface} IP assignment (192.168.144.x)"
            else:
                status_hint = f"{eth_iface} IP: {eth_ip}, pinging camera"

            if attempts >= max_attempts:
                print(f"\n[!] Camera did not reply to ping after {max_attempts}s.")
                print(f"    Check: 1) Camera 12V-24V power LED, 2) Ethernet RJ45 cable, 3) {eth_iface} IP (192.168.144.100)")
                print("    Attempting RTSP connection anyway...", flush=True)
                break
            print(f"    Checking camera network stack ({attempts}/{max_attempts} - {status_hint})...", flush=True)
            time.sleep(1.0)

        if ping_camera(siyi_host):
            print(f"[+] SIYI Camera at {siyi_host} is REACHABLE and READY!", flush=True)

    # 3. Setup Rolling Bounded Recording (prevents disk exhaustion on 24/7 operation)
    recordings_dir = REPO_ROOT / "data" / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    rec_prefix = "picam_live" if camera_type == "pi" else "siyi_live"

    cfg_yaml = {}
    try:
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = (REPO_ROOT / cfg_file).resolve()
        if cfg_file.is_file():
            cfg_yaml = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    except Exception:
        cfg_yaml = {}
    ev_yaml = cfg_yaml.get("events", {}) if isinstance(cfg_yaml, dict) else {}
    max_recordings_mb = float(ev_yaml.get("max_recordings_mb", 2048.0))
    segment_seconds = 0.0 if record_out else float(ev_yaml.get("recording_segment_seconds", 300.0))

    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_record_path = Path(record_out).resolve() if record_out else recordings_dir / f"{rec_prefix}_{session_ts}.mp4"
    temp_record_path = final_record_path.with_name(f".{final_record_path.stem}.partial.mp4")

    video_writer: Optional[AsyncVideoWriter] = None
    frames_recorded = 0
    app_ref: dict[str, Optional[IntrusionDetectionApp]] = {"app": None}

    def _update_latest_symlink(target_file: Path) -> None:
        latest_link = REPO_ROOT / f"{rec_prefix}_latest.mp4"
        latest_link.unlink(missing_ok=True)
        try:
            latest_link.symlink_to(target_file)
        except Exception:
            pass

    def _on_segment_done(done_path: Path) -> None:
        _update_latest_symlink(done_path)
        active_app = app_ref.get("app")
        if active_app is not None and getattr(active_app, "retention", None) is not None:
            active_partial = video_writer.active_partial_path() if video_writer else None
            active_app.retention.enforce_recordings_budget(active_partial=active_partial)

    def _can_record_disk_ok() -> bool:
        active_app = app_ref.get("app")
        if active_app is not None and getattr(active_app, "retention", None) is not None:
            return not active_app.retention.check_storage().is_critical
        return True

    if record:
        # Clean orphaned .partial.mp4 files from prior crashes before starting
        try:
            from intrusion_system.events.database import EventDatabase
            from intrusion_system.events.retention import RetentionManager
            boot_db = EventDatabase(ev_yaml.get("database_path", "data/database/events.db"))
            boot_ret = RetentionManager(
                database=boot_db,
                evidence_dir=ev_yaml.get("evidence_dir", "data/events"),
                max_storage_usage_percent=float(ev_yaml.get("max_storage_usage_percent", 85.0)),
                min_free_space_mb=float(ev_yaml.get("min_free_space_mb", 2048.0)),
                recordings_dir=recordings_dir,
                max_recordings_mb=max_recordings_mb,
            )
            cleaned = boot_ret.enforce_recordings_budget()
            if cleaned:
                print(f"[+] Cleaned {cleaned} orphaned/expired recording(s) to enforce {int(max_recordings_mb)} MB rolling cap")
        except Exception:
            pass

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = AsyncVideoWriter(
            str(temp_record_path),
            fourcc,
            25.0,
            (1280, 720),
            max_queue=75,
            segment_seconds=segment_seconds,
            recordings_dir=recordings_dir,
            prefix=rec_prefix,
            on_segment_finalized=_on_segment_done,
            can_write_fn=_can_record_disk_ok,
        )
        if video_writer.isOpened():
            if segment_seconds > 0:
                print(f"[+] Live rolling recording enabled: {int(segment_seconds)}s segments, {int(max_recordings_mb)} MB max cap")
            else:
                print(f"[+] Live tactical video recording to: {final_record_path.name} (Async I/O decoupled)")
        else:
            print(f"[!] Warning: Could not open video writer for {temp_record_path}")
            video_writer = None

    # 4. Pipeline Config Overrides
    if camera_type == "pi":
        if jetson_host:
            cam_config = {
                "type": "csi",
                "model": "imx708",
                "source": "nvarguscamerasrc",
                "sensor_id": sensor_id,
                "width": 1280,
                "height": 720,
                "fps": 30,
                "flip_method": 2 if flip_method is None else flip_method,
                "wbmode": 1,
                "contrast": 1.15,
                "brightness": -0.05,
                "saturation": 1.25,
            }
        else:
            cam_config = {
                "type": "csi",
                "model": cfg_yaml.get("camera", {}).get("model", "imx708"),
                "source": "libcamera",
                "backend": cfg_yaml.get("camera", {}).get("backend", "auto"),
                "sensor_id": sensor_id,
                "width": 1280,
                "height": 720,
                "fps": int(cfg_yaml.get("camera", {}).get("fps", 25) or 25),
                "flip_method": int(cfg_yaml.get("camera", {}).get("flip_method", 0)) if flip_method is None else flip_method,
                "wbmode": int(cfg_yaml.get("camera", {}).get("wbmode", 1)),
                "contrast": float(cfg_yaml.get("camera", {}).get("contrast", 1.0)),
                "brightness": float(cfg_yaml.get("camera", {}).get("brightness", 0.0)),
                "saturation": float(cfg_yaml.get("camera", {}).get("saturation", 1.0)),
                "autofocus_mode": str(cfg_yaml.get("camera", {}).get("autofocus_mode", "continuous")),
                "replace": True,
            }
    else:
        siyi_host = _extract_rtsp_host(camera_source)
        cam_config = {
            "type": "siyi",
            "model": "siyi_a8_mini",
            "source": camera_source,
            "control_host": siyi_host,
            "control_port": 37260,
            "width": 1280,
            "height": 720,
            "fps": 25,
            "replace": True,
        }

    overrides = {
        "camera": cam_config,
        "detection": {
            "detector_backend": "auto",
            "model_path": engine_path,
            "target_classes": ["person"],
            "imgsz": imgsz,
            "confidence_threshold": 0.28,
            "nms_iou_threshold": 0.45,
            "max_motion_slices": int(cfg_yaml.get("detection", {}).get("max_motion_slices", 2 if jetson_host else 0)),
            "enable_motion_gating": True,
        },
        "motion": {
            "camera_motion_compensation": False,  # Optimized for higher FPS
            "detect_shadows": False,
            "analysis_width": 400,
        },
        "system": {
            "display": gui and display_available(),
        },
        "events": {
            "detected_intruder_dir": "detected_intruder",
            "recordings_dir": str(recordings_dir),
            "max_recordings_mb": max_recordings_mb,
            "record_video_clips": False,  # Avoid duplicate sub-clips while whole stream records
        },
    }

    print(f"\n[*] Initializing {host_label} AI Surveillance Pipeline...", flush=True)
    app = IntrusionDetectionApp(config_path=config_path, config_overrides=overrides)
    app_ref["app"] = app

    # Link live app, CameraController & HUD notifier to the Web Dashboard remote API
    try:
        from scripts.serve_dashboard import set_system_context
        set_system_context(
            app=app,
            camera_controller=app.camera_controller,
            hud_notifier=app.hud_renderer.notify_gimbal if hasattr(app, "hud_renderer") else None,
        )
    except Exception:
        pass

    # Frame observer: writes full HUD overlay to the live recording file & feeds web preview
    def on_frame_record(packet, tracks, detections, candidates, hud_frame=None):
        nonlocal frames_recorded
        target_visual = hud_frame if hud_frame is not None else packet.image

        if video_writer is not None:
            video_writer.write(target_visual)
            frames_recorded += 1

        # Feed the low-resource web preview buffer (downscaled 640x360 @ 4 FPS, on-demand)
        try:
            from scripts.serve_dashboard import update_live_preview_frame
            update_live_preview_frame(target_visual, target_fps=4.0, max_w=640, quality=60)
        except Exception:
            pass

    app.frame_observer = on_frame_record

    # Event observer: prints live alert banner & notifies LoRa status
    def on_event_alert(event_id, packet, candidate, zone):
        threat = getattr(candidate, "threat_category", "HUMAN").upper()
        cls_name = getattr(candidate, "class_name", "PERSON").upper()
        conf = getattr(candidate, "confidence", 1.0)
        track_id = getattr(candidate, "track_id", 0)
        lora_status = ""
        if hasattr(app, "lora_transmitter") and app.lora_transmitter:
            lora_status = f" | [LoRa Broadcast: {app.lora_transmitter.latest_count:02d} person(s)]"
        print(f"\n🚨 [THREAT DETECTED] Track #{track_id} ({threat}: {cls_name} - {conf:.0%}){lora_status} in '{zone.zone_name}'")
        print(f"   ↳ Evidence queued for Google Drive sync & local auto-cleanup")

    app.event_observer = on_event_alert

    if gui and display_available():
        app.enable_display = True
        print("[+] Live Cyber-Tactical HUD GUI window is active on DISPLAY=:0")
        print("    ⌨️  Keyboard Controls:")
        print("       - ⬅️ ➡️ (or J/L)  : Pan Gimbal Left / Right (-5° / +5°)")
        print("       - ⬆️ ⬇️ (or I/K)  : Tilt Gimbal Up / Down (+5° / -5°)")
        print("       - 'c' or SPACE   : Recenter Gimbal to Forward Overview (0°, -15°)")
        print("       - '+' / '-'      : Zoom In / Zoom Out")
        print("       - '0'            : Stop Zoom")
        print("       - 'f'            : Trigger Camera Autofocus")
        print("       - 's'            : Save Instant Intruder Evidence Snapshot")
        print("       - 'z'            : Toggle Security Detection Zones")
        print("       - 'h'            : Toggle HUD Telemetry Overlay")
        print("       - 'q' or ESC     : Quit surveillance cleanly\n")
    else:
        app.enable_display = False
        print("[*] Running in headless mode (telemetry streamed to web dashboard).\n")

    # 5. Run Live Pipeline
    try:
        app.start()
    except KeyboardInterrupt:
        print("\n[!] User interrupted surveillance feed.")
    except RuntimeError as e:
        if "Video source could not start" in str(e):
            print("\n" + "=" * 75)
            print(" [!] CAMERA INITIALIZATION ERROR: Video source could not initialize.")
            if camera_type == "pi":
                if jetson_host:
                    print("     The NVIDIA Argus Daemon is locked from an aborted session.")
                    print("     Run this command in your terminal to unlock the CSI camera:")
                    print("         sudo systemctl restart nvargus-daemon")
                    print("     Then re-run: ./run --live --pi")
                else:
                    print(f"     Could not open Raspberry Pi CSI camera on CAM{sensor_id}.")
                    print("     Verify camera detection in your terminal:")
                    print("         rpicam-hello --list-cameras")
                    print("     If connected to the second CSI port, try: ./run --pi --sensor-id 1")
            else:
                print(f"     Check SIYI camera Ethernet connection ({_extract_rtsp_host(camera_source)}).")
            print("=" * 75 + "\n")
        else:
            print(f"\n[!] Surveillance runtime error: {e}")
    finally:
        print("\n[*] Stopping surveillance pipeline...", flush=True)
        # Finalize recorded video BEFORE app.stop() shuts down cloud_uploader
        saved_last_segment: Optional[Path] = None
        if video_writer is not None:
            saved_last_segment = video_writer.release()
            if saved_last_segment is None and temp_record_path.exists():
                temp_record_path.replace(final_record_path)
                saved_last_segment = final_record_path
            if saved_last_segment is not None and saved_last_segment.exists():
                _update_latest_symlink(saved_last_segment)
                print(f"[+] Live video recording saved: {saved_last_segment} ({frames_recorded} frames)", flush=True)

        app.stop()

        # Auto-upload to Google Drive if requested
        if upload_on_exit:
            sync_to_google_drive()

        # Auto-shutdown if requested
        if shutdown_on_exit:
            print("[*] Flushing filesystem caches...")
            subprocess.run(["sync"])
            time.sleep(2)
            print(f"[*] Shutting down {host_label} via systemctl poweroff...")
            subprocess.run(["systemctl", "poweroff"])

        print("[+] Surveillance session finished cleanly.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=["siyi", "pi"], default=None, help="Camera selection: 'siyi' (SIYI A8 mini RTSP) or 'pi' (Raspberry Pi CSI Camera)")
    parser.add_argument("--pi", action="store_true", help="Shortcut: use Raspberry Pi CSI Camera (IMX708 / IMX219 / IMX477)")
    parser.add_argument("--siyi", action="store_true", help="Shortcut: use SIYI A8 mini PTZ RTSP camera")
    parser.add_argument("--sensor-id", type=int, default=0, help="Pi CSI port index (0 = CAM0, 1 = CAM1)")
    parser.add_argument("--flip", type=int, default=None, help="CSI flip method (0=normal, 2=180 deg, 4=hflip, 6=vflip)")
    parser.add_argument("--source", default="rtsp://192.168.144.25:8554/main.264", help="SIYI RTSP camera stream URL")
    parser.add_argument("--model", "--engine", dest="engine", default=None, help="Path to YOLO model (.hef, _ncnn_model, .onnx, .pt, or .engine)")
    parser.add_argument("--config", default=None, help="Configuration YAML file (auto-detected if omitted)")
    parser.add_argument("--imgsz", type=int, default=416, help="Inference resolution")
    parser.add_argument("--no-gui", action="store_true", help="Disable GUI window (headless mode)")
    parser.add_argument("--no-wait", action="store_true", help="Do not wait for camera/link")
    parser.add_argument("--no-record", action="store_true", help="Disable recording the live video")
    parser.add_argument("--record-out", help="Custom output path for live recording")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable local web dashboard server")
    parser.add_argument("--port", type=int, default=8080, help="Web dashboard port")
    parser.add_argument("--upload", action="store_true", help="Upload evidence and recordings to Google Drive on exit")
    parser.add_argument("--shutdown", action="store_true", help="Power off the host when surveillance exits")
    args = parser.parse_args()

    if args.pi and args.siyi:
        parser.error("Cannot specify both --pi and --siyi at the same time.")
    selected_camera = "siyi"
    if args.pi:
        selected_camera = "pi"
    elif args.siyi:
        selected_camera = "siyi"
    elif args.camera:
        selected_camera = args.camera

    run_siyi_surveillance(
        config_path=args.config,
        camera_source=args.source,
        camera_type=selected_camera,
        engine_path=args.engine,
        imgsz=args.imgsz,
        gui=not args.no_gui,
        wait_for_link=not args.no_wait,
        record=not args.no_record,
        record_out=args.record_out,
        dashboard=not args.no_dashboard,
        dashboard_port=args.port,
        upload_on_exit=args.upload,
        shutdown_on_exit=args.shutdown,
        sensor_id=args.sensor_id,
        flip_method=args.flip,
    )
