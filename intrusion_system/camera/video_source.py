"""Thread-safe, resilient video acquisition subsystem with frozen-frame detection and auto-reconnect."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import re
import queue
import select
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np


def is_jetson_platform() -> bool:
    """Returns True when running on an NVIDIA Jetson (L4T) device."""
    return Path("/etc/nv_tegra_release").is_file()


def is_raspberry_pi_platform() -> bool:
    """Returns True when running on a Raspberry Pi SBC."""
    model_file = Path("/proc/device-tree/model")
    if model_file.is_file():
        try:
            model = model_file.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore").lower()
            return "raspberry pi" in model
        except OSError:
            pass
    return False


@dataclass
class FramePacket:
    """Represents a single captured video frame with metadata."""
    frame_id: int
    timestamp: float           # UTC unix timestamp
    image: np.ndarray          # Original unadulterated BGR image
    width: int
    height: int
    source_name: str
    is_corrupted: bool = False
    is_frozen: bool = False


class VideoSource(ABC):
    """Abstract base class for all video acquisition backends."""

    def _ensure_zoom_state(self) -> None:
        if not hasattr(self, "_zoom_lock"):
            self._zoom_lock = threading.Lock()
            self._digital_zoom = 1.0
            self._digital_pan_x = 0.0
            self._digital_pan_y = 0.0
            self._max_digital_zoom = 6.0

    def set_digital_zoom(
        self,
        zoom: float,
        pan_x: Optional[float] = None,
        pan_y: Optional[float] = None,
    ) -> float:
        """Sets software/ROI digital zoom level [1.0, max] and optional normalized pan."""
        self._ensure_zoom_state()
        with self._zoom_lock:
            clamped = max(1.0, min(self._max_digital_zoom, float(zoom)))
            self._digital_zoom = round(clamped, 2)
            if self._digital_zoom <= 1.0:
                self._digital_zoom = 1.0
                self._digital_pan_x = 0.0
                self._digital_pan_y = 0.0
            else:
                if pan_x is not None:
                    self._digital_pan_x = round(max(-1.0, min(1.0, float(pan_x))), 3)
                if pan_y is not None:
                    self._digital_pan_y = round(max(-1.0, min(1.0, float(pan_y))), 3)
            return self._digital_zoom

    def zoom_in(self, step: float = 0.2) -> float:
        """Increases digital ROI zoom level by step."""
        self._ensure_zoom_state()
        with self._zoom_lock:
            new_zoom = round(min(self._max_digital_zoom, self._digital_zoom + max(0.05, float(step))), 2)
            self._digital_zoom = max(1.0, new_zoom)
            return self._digital_zoom

    def zoom_out(self, step: float = 0.2) -> float:
        """Decreases digital ROI zoom level by step, re-centering at 1.0x."""
        self._ensure_zoom_state()
        with self._zoom_lock:
            new_zoom = round(max(1.0, self._digital_zoom - max(0.05, float(step))), 2)
            self._digital_zoom = new_zoom
            if self._digital_zoom <= 1.0:
                self._digital_zoom = 1.0
                self._digital_pan_x = 0.0
                self._digital_pan_y = 0.0
            return self._digital_zoom

    def reset_digital_zoom(self) -> float:
        """Resets digital zoom to 1.0x and centers pan."""
        return self.set_digital_zoom(1.0, pan_x=0.0, pan_y=0.0)

    def pan_digital_roi(self, delta_x: float = 0.0, delta_y: float = 0.0) -> tuple[float, float]:
        """Nudges the digital zoom ROI window in normalized [-1.0, 1.0] coordinates."""
        self._ensure_zoom_state()
        with self._zoom_lock:
            self._digital_pan_x = round(max(-1.0, min(1.0, self._digital_pan_x + float(delta_x))), 3)
            self._digital_pan_y = round(max(-1.0, min(1.0, self._digital_pan_y + float(delta_y))), 3)
            return (self._digital_pan_x, self._digital_pan_y)

    def center_digital_roi(self) -> tuple[float, float]:
        """Centers the digital zoom ROI window without changing current zoom magnification."""
        self._ensure_zoom_state()
        with self._zoom_lock:
            self._digital_pan_x = 0.0
            self._digital_pan_y = 0.0
            return (0.0, 0.0)

    def get_digital_zoom_status(self) -> dict[str, Any]:
        """Returns a snapshot of current digital ROI zoom and pan coordinates."""
        self._ensure_zoom_state()
        with self._zoom_lock:
            return {
                "zoom_level": self._digital_zoom,
                "max_zoom_level": self._max_digital_zoom,
                "pan_x": self._digital_pan_x,
                "pan_y": self._digital_pan_y,
                "is_zoomed": self._digital_zoom > 1.001,
            }

    def _apply_digital_zoom(self, frame: np.ndarray) -> np.ndarray:
        """Crops ROI according to current digital zoom & pan, resizing smoothly back to frame size."""
        if frame is None or frame.size == 0:
            return frame
        self._ensure_zoom_state()
        with self._zoom_lock:
            zoom = self._digital_zoom
            pan_x = self._digital_pan_x
            pan_y = self._digital_pan_y

        if zoom <= 1.001:
            return frame

        h, w = frame.shape[:2]
        if h < 4 or w < 4:
            return frame

        crop_w = max(2, min(w, int(round(w / zoom))))
        crop_h = max(2, min(h, int(round(h / zoom))))
        max_dx = (w - crop_w) / 2.0
        max_dy = (h - crop_h) / 2.0
        x1 = int(round(max_dx + pan_x * max_dx))
        y1 = int(round(max_dy + pan_y * max_dy))
        x1 = max(0, min(w - crop_w, x1))
        y1 = max(0, min(h - crop_h, y1))

        roi = frame[y1 : y1 + crop_h, x1 : x1 + crop_w]
        if roi.size == 0:
            return frame
        return cv2.resize(roi, (w, h), interpolation=cv2.INTER_LINEAR)

    def _apply_zoom_to_packet(self, packet: Optional[FramePacket]) -> Optional[FramePacket]:
        """Applies digital ROI zoom to a dequeued/generated FramePacket in-place."""
        if packet is None or packet.is_corrupted:
            return packet
        zoomed = self._apply_digital_zoom(packet.image)
        if zoomed is not packet.image:
            packet.image = zoomed
            packet.height, packet.width = zoomed.shape[:2]
        return packet

    @abstractmethod
    def start(self) -> bool:
        """Starts acquisition."""
        pass

    @abstractmethod
    def stop(self) -> None:
        """Stops acquisition and releases all resources."""
        pass

    @abstractmethod
    def read(self, timeout: float = 1.0) -> Optional[FramePacket]:
        """Retrieves the latest available frame from the buffer."""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """Returns True if the video stream is active and healthy."""
        pass

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """Returns stream performance metrics."""
        pass


class RTSPVideoSource(VideoSource):
    """High-resilience RTSP video source with background capture, frozen-frame detection, and auto-reconnect."""

    def __init__(
        self,
        url: str,
        name: str = "siyi_stream",
        target_fps: int = 25,
        queue_size: int = 3,
        frozen_timeout_sec: float = 3.0,
        reconnect_initial_delay: float = 1.0,
        reconnect_max_delay: float = 30.0,
        gstreamer_pipeline: str = "",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.url = url
        self.name = name
        self.target_fps = target_fps
        self.queue_size = queue_size
        self.frozen_timeout_sec = frozen_timeout_sec
        self.reconnect_initial_delay = reconnect_initial_delay
        self.reconnect_max_delay = reconnect_max_delay
        self.gstreamer_pipeline = gstreamer_pipeline
        self.logger = logger or logging.getLogger(__name__)

        self._frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=queue_size)
        self._running = threading.Event()
        self._stop_event = threading.Event()
        self._connected = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

        self._frame_id = 0
        self._last_frame_time = 0.0
        self._dropped_frames = 0
        self._reconnect_count = 0
        self._last_frame_hash: Optional[int] = None
        self._last_hash_change_time = 0.0

    def _build_pipeline(self) -> str | int:
        if self.gstreamer_pipeline:
            return self.gstreamer_pipeline

        # Check for GStreamer support in OpenCV
        build_info = cv2.getBuildInformation()
        if re.search(r"GStreamer:\s+YES", build_info) and self.url.startswith("rtsp://"):
            # Optimal low-latency GStreamer pipeline for RTSP / Jetson
            # Uses rtspsrc with minimal latency and frame dropping
            pipe = (
                f"rtspsrc location={self.url} protocols=tcp latency=100 drop-on-latency=true "
                f"! rtph264depay ! h264parse ! decodebin ! videoconvert ! video/x-raw, format=BGR ! appsink drop=true sync=false"
            )
            return pipe
        return self.url

    def _open_capture(self) -> bool:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        pipeline = self._build_pipeline()
        self.logger.info("Opening video capture for source '%s'...", self.name)
        
        backend = cv2.CAP_GSTREAMER if isinstance(pipeline, str) and "appsink" in pipeline else cv2.CAP_FFMPEG
        try:
            options = []
            if backend == cv2.CAP_FFMPEG and hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                options = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500]
            self._cap = cv2.VideoCapture(pipeline, backend, options) if options else cv2.VideoCapture(pipeline, backend)
        except Exception:
            self.logger.error("Capture initialization failed", exc_info=True)
            self._connected.clear()
            return False

        if self._cap and self._cap.isOpened():
            # Minimize buffer delay in OpenCV
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._connected.set()
            self._last_hash_change_time = time.time()
            self.logger.info("Successfully connected to video stream '%s'", self.name)
            return True
        
        self.logger.warning("Failed to open video stream '%s' at URL '%s'", self.name, self.url)
        self._connected.clear()
        return False

    def _capture_loop(self) -> None:
        try:
            self._capture_frames()
        except Exception:
            self.logger.exception("Camera acquisition worker failed")
        finally:
            self._connected.clear()
            self._running.clear()
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def _capture_frames(self) -> None:
        reconnect_delay = self.reconnect_initial_delay

        while self._running.is_set():
            if not self._connected.is_set():
                self.logger.info("Attempting reconnection to '%s' in %.1fs...", self.name, reconnect_delay)
                if self._stop_event.wait(reconnect_delay):
                    break
                self._reconnect_count += 1
                if self._open_capture():
                    reconnect_delay = self.reconnect_initial_delay
                else:
                    reconnect_delay = min(self.reconnect_max_delay, reconnect_delay * 1.8)
                continue

            if self._cap is None or not self._cap.isOpened():
                self._connected.clear()
                continue

            ret, frame = self._cap.read()
            now = time.time()

            if not ret or frame is None or frame.size == 0:
                self.logger.warning("Corrupted or empty frame received from '%s'. Triggering reconnect.", self.name)
                self._connected.clear()
                continue

            # Frozen frame detection: sample a small thumbnail hash
            small = cv2.resize(frame, (32, 18), interpolation=cv2.INTER_NEAREST)
            frame_hash = hash(small.tobytes())
            is_frozen = False

            if self._last_frame_hash == frame_hash:
                if now - self._last_hash_change_time > self.frozen_timeout_sec:
                    is_frozen = True
                    self.logger.warning("Stream '%s' has been frozen for > %.1fs", self.name, self.frozen_timeout_sec)
            else:
                self._last_frame_hash = frame_hash
                self._last_hash_change_time = now

            if not self._running.is_set():
                break
            if is_frozen:
                self._connected.clear()
                self._dropped_frames += 1
                continue
            self._frame_id += 1
            self._last_frame_time = now

            packet = FramePacket(
                frame_id=self._frame_id,
                timestamp=now,
                image=frame,
                width=frame.shape[1],
                height=frame.shape[0],
                source_name=self.name,
                is_corrupted=False,
                is_frozen=is_frozen,
            )

            # Ensure we discard oldest if queue is full to avoid latency lag
            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                    self._dropped_frames += 1
                except queue.Empty:
                    pass

            try:
                self._frame_queue.put_nowait(packet)
            except queue.Full:
                self._dropped_frames += 1

    def start(self) -> bool:
        if self._running.is_set():
            return True
        if self._thread and self._thread.is_alive():
            self.logger.error("Previous capture worker has not stopped")
            return False
        self._stop_event.clear()
        self._running.set()
        self._open_capture()
        self._thread = threading.Thread(target=self._capture_loop, name=f"RTSPCap_{self.name}", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._running.clear()
        self._stop_event.set()
        self._connected.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
            if self._thread.is_alive():
                self.logger.error("Capture worker is still blocked; restart is inhibited")
                return
        elif self._cap is not None:
            self._cap.release()
            self._cap = None
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def read(self, timeout: float = 1.0) -> Optional[FramePacket]:
        try:
            return self._apply_zoom_to_packet(self._frame_queue.get(timeout=timeout))
        except queue.Empty:
            return None

    def is_connected(self) -> bool:
        return self._connected.is_set()

    def get_stats(self) -> dict[str, Any]:
        return {
            "source_name": self.name,
            "connected": self.is_connected(),
            "frame_id": self._frame_id,
            "dropped_frames": self._dropped_frames,
            "reconnect_count": self._reconnect_count,
            "last_frame_timestamp": self._last_frame_time,
            "queue_depth": self._frame_queue.qsize(),
        }


class USBVideoSource(VideoSource):
    """Low-latency threaded video source for USB webcams and integrated laptop cameras (V4L2)."""

    def __init__(
        self,
        device_index: int = 0,
        name: str = "laptop_webcam",
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        fps: Optional[int] = None,
        queue_size: int = 2,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.device_index = device_index
        self.name = name
        self.width = width
        self.height = height
        self.target_fps = fps if fps is not None else target_fps
        self.queue_size = queue_size
        self.logger = logger or logging.getLogger(__name__)

        self._frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=queue_size)
        self._running = threading.Event()
        self._stop_event = threading.Event()
        self._connected = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_id = 0
        self._last_frame_time = 0.0
        self._dropped_frames = 0

    def _open_device(self) -> bool:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

        self.logger.info("Opening USB camera index %d...", self.device_index)
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2
        self._cap = cv2.VideoCapture(int(self.device_index), backend)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = cv2.VideoCapture(int(self.device_index), cv2.CAP_ANY)

        if self._cap and self._cap.isOpened():
            # Configure optimal resolution and low buffer depth
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS) or self.target_fps
            self.logger.info("USB camera opened successfully: %dx%d @ %.1f FPS", actual_w, actual_h, actual_fps)
            self._connected.set()
            return True

        self.logger.warning("Failed to open USB camera at index %d", self.device_index)
        self._connected.clear()
        return False

    def _capture_loop(self) -> None:
        try:
            self._capture_frames()
        except Exception:
            self.logger.exception("Camera acquisition worker failed")
        finally:
            self._connected.clear()
            self._running.clear()
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def _capture_frames(self) -> None:
        while self._running.is_set():
            if not self._connected.is_set():
                if self._stop_event.wait(1.0):
                    break
                if not self._open_device():
                    continue

            if self._cap is None or not self._cap.isOpened():
                self._connected.clear()
                continue

            ret, frame = self._cap.read()
            now = time.time()

            if not ret or frame is None or frame.size == 0:
                self.logger.warning("Empty frame received from USB camera index %d", self.device_index)
                self._connected.clear()
                self._stop_event.wait(0.05)
                continue

            self._frame_id += 1
            self._last_frame_time = now

            packet = FramePacket(
                frame_id=self._frame_id,
                timestamp=now,
                image=frame,
                width=frame.shape[1],
                height=frame.shape[0],
                source_name=self.name,
                is_corrupted=False,
                is_frozen=False,
            )

            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                    self._dropped_frames += 1
                except queue.Empty:
                    pass

            try:
                self._frame_queue.put_nowait(packet)
            except queue.Full:
                self._dropped_frames += 1

    def start(self) -> bool:
        if self._running.is_set():
            return True
        if self._thread and self._thread.is_alive():
            return False
        self._stop_event.clear()
        self._running.set()
        if not self._open_device():
            self._running.clear()
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            return False
        self._thread = threading.Thread(target=self._capture_loop, name=f"USBCap_{self.name}", daemon=True)
        self._thread.start()
        return self._connected.is_set()

    def stop(self) -> None:
        self._running.clear()
        self._stop_event.set()
        self._connected.clear()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4.0)
            if self._thread.is_alive():
                self.logger.error("Capture worker is still blocked; restart is inhibited")
                return
        elif self._cap is not None:
            self._cap.release()
            self._cap = None
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def read(self, timeout: float = 1.0) -> Optional[FramePacket]:
        try:
            return self._apply_zoom_to_packet(self._frame_queue.get(timeout=timeout))
        except queue.Empty:
            return None

    def is_connected(self) -> bool:
        return self._connected.is_set()

    def get_stats(self) -> dict[str, Any]:
        return {
            "source_name": self.name,
            "connected": self.is_connected(),
            "frame_id": self._frame_id,
            "dropped_frames": self._dropped_frames,
            "last_frame_timestamp": self._last_frame_time,
            "queue_depth": self._frame_queue.qsize(),
        }


class CSIArgusVideoSource(VideoSource):
    """Hardware-accelerated MIPI CSI video source using NVIDIA Tegra ISP (nvarguscamerasrc).

    Optimized for Raspberry Pi Camera Module 3 (Sony IMX708) and Pi Camera Module 2 (IMX219)
    on Jetson Nano with hardware debayering, 180° flip correction, and de-haze color balancing.
    """

    def __init__(
        self,
        sensor_id: int = 0,
        name: str = "picam3_csi",
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
        fps: Optional[int] = None,
        flip_method: int = 2,
        wbmode: int = 1,
        contrast: float = 1.35,
        brightness: float = -0.08,
        saturation: float = 1.45,
        isp_saturation: float = 1.3,
        queue_size: int = 2,
        auto_reboot_on_failure: bool = True,
        max_init_retries: int = 8,
        init_retry_delay_sec: float = 2.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.sensor_id = sensor_id
        self.name = name
        self.width = width
        self.height = height
        self.target_fps = fps if fps is not None else target_fps
        self.flip_method = flip_method
        self.wbmode = wbmode
        self.contrast = contrast
        self.brightness = brightness
        self.saturation = saturation
        self.isp_saturation = isp_saturation
        self.queue_size = queue_size
        self.auto_reboot_on_failure = auto_reboot_on_failure
        self.max_init_retries = max_init_retries
        self.init_retry_delay_sec = init_retry_delay_sec
        self.logger = logger or logging.getLogger(__name__)

        self._frame_bytes = self.width * self.height * 3
        self._frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=queue_size)
        self._running = threading.Event()
        self._stop_event = threading.Event()
        self._connected = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._frame_id = 0
        self._last_frame_time = 0.0
        self._dropped_frames = 0

    def _restart_nvargus_daemon(self) -> bool:
        """Restarts the NVIDIA Argus Camera Daemon (nvargus-daemon) to unlock CSI sensor."""
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return True
        self.logger.warning("Attempting automated recovery: restarting nvargus-daemon via sudo...")
        try:
            res = subprocess.run(
                ["sudo", "systemctl", "restart", "nvargus-daemon"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=12.0
            )
            time.sleep(2.5)
            if res.returncode == 0:
                self.logger.info("Successfully restarted nvargus-daemon")
                return True
            else:
                self.logger.error("Failed to restart nvargus-daemon (exit %d): %s", res.returncode, res.stderr.decode(errors="ignore"))
                return False
        except Exception as exc:
            self.logger.error("Exception restarting nvargus-daemon: %s", exc)
            return False

    def _trigger_system_reboot(self, reason: str) -> None:
        """Triggers emergency system reboot when camera hardware enters unrecoverable state."""
        if os.environ.get("PYTEST_CURRENT_TEST") or not self.auto_reboot_on_failure:
            self.logger.warning("Automated reboot suppressed by test/safety flag (Reason: %s)", reason)
            return
        self.logger.critical("=" * 75)
        self.logger.critical(" [CRITICAL] CSI CAMERA HARDWARE UNRESPONSIVE: %s", reason)
        self.logger.critical(" Triggering emergency system reboot to reset Tegra ISP and camera hardware...")
        self.logger.critical("=" * 75)
        try:
            subprocess.run(["sync"], timeout=5.0)
            time.sleep(1.0)
            subprocess.run(["sudo", "systemctl", "reboot"], timeout=5.0)
        except Exception as exc:
            self.logger.error("Failed to execute systemctl reboot: %s", exc)
            try:
                subprocess.run(["sudo", "reboot"], timeout=5.0)
            except Exception:
                pass

    def _open_device(self) -> bool:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass
            self._proc = None

        self.logger.info("Opening CSI Argus camera sensor-id %d (%dx%d @ %d FPS)...", self.sensor_id, self.width, self.height, self.target_fps)
        cmd = [
            "gst-launch-1.0", "-q",
            "nvarguscamerasrc", f"sensor-id={self.sensor_id}",
            f"wbmode={self.wbmode}",
            f"saturation={self.isp_saturation}", "!",
            "nvvidconv", f"flip-method={self.flip_method}", "!",
            f"video/x-raw,format=I420,width={self.width},height={self.height}", "!",
            "videobalance",
            f"contrast={self.contrast}",
            f"brightness={self.brightness}",
            f"saturation={self.saturation}", "!",
            "videoconvert", "!",
            "video/x-raw,format=BGR", "!",
            "fdsink", "fd=1"
        ]

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=self._frame_bytes * 2
            )
            raw = self._read_exact(self._frame_bytes, timeout_sec=4.0)
            if len(raw) == self._frame_bytes:
                self._connected.set()
                self.logger.info("CSI Argus camera sensor-id %d connected successfully", self.sensor_id)
                now = time.time()
                self._frame_id += 1
                self._last_frame_time = now
                frame = np.frombuffer(raw, dtype=np.uint8).copy().reshape((self.height, self.width, 3))
                packet = FramePacket(
                    frame_id=self._frame_id,
                    timestamp=now,
                    image=frame,
                    width=self.width,
                    height=self.height,
                    source_name=self.name,
                    is_corrupted=False,
                    is_frozen=False,
                )
                self._frame_queue.put_nowait(packet)
                return True
        except Exception:
            self.logger.exception("Failed to launch GStreamer nvarguscamerasrc pipeline")

        err_msg = ""
        if self._proc is not None:
            try:
                err_bytes = self._proc.stderr.read() if self._proc.stderr else b""
                if isinstance(err_bytes, (bytes, bytearray)):
                    err_msg = err_bytes.decode("utf-8", errors="ignore").strip()
                elif isinstance(err_bytes, str):
                    err_msg = err_bytes.strip()
            except Exception:
                pass

        if err_msg and isinstance(err_msg, str):
            self.logger.warning("CSI camera pipeline error: %s", err_msg)
            if any(marker in err_msg for marker in ("Failed to create CaptureSession", "CaptureProvider destroyed", "No camera available")):
                self.logger.warning("NVIDIA Argus Daemon is locked or desynced. Triggering daemon reset...")
                self._restart_nvargus_daemon()

        self.logger.warning("Failed to open CSI camera sensor-id %d", self.sensor_id)
        self._connected.clear()
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None
        return False

    def _capture_loop(self) -> None:
        try:
            self._capture_frames()
        except Exception:
            self.logger.exception("CSI Camera acquisition worker failed")
        finally:
            self._connected.clear()
            self._running.clear()
            if self._proc is not None:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
                self._proc = None

    def _read_exact(self, num_bytes: int, timeout_sec: float = 3.0) -> bytes:
        """Reads exactly num_bytes from process stdout pipe with timeout protection."""
        if self._proc is None or self._proc.stdout is None:
            return b""
        chunks = []
        remaining = num_bytes
        while remaining > 0 and self._running.is_set():
            has_fileno = False
            try:
                fn = self._proc.stdout.fileno()
                has_fileno = isinstance(fn, int) and fn >= 0
            except Exception:
                has_fileno = False

            if has_fileno:
                try:
                    rlist, _, _ = select.select([self._proc.stdout], [], [], timeout_sec)
                    if not rlist:
                        break
                except Exception:
                    pass

            try:
                chunk = self._proc.stdout.read(min(remaining, 65536))
            except Exception:
                break
            if not chunk or not isinstance(chunk, (bytes, bytearray)):
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _capture_frames(self) -> None:
        consecutive_failures = 0
        max_runtime_failures = 12
        while self._running.is_set():
            if not self._connected.is_set() or self._proc is None or self._proc.poll() is not None:
                if self._stop_event.wait(1.0):
                    break
                consecutive_failures += 1
                self.logger.warning("CSI camera reconnection attempt %d/%d...", consecutive_failures, max_runtime_failures)
                if consecutive_failures >= 2 and consecutive_failures % 2 == 0:
                    self._restart_nvargus_daemon()
                if consecutive_failures >= max_runtime_failures:
                    self.logger.critical("CSI camera permanently lost in runtime (%d attempts). Rebooting...", consecutive_failures)
                    self._trigger_system_reboot("CSI camera stream lost and unrecoverable in runtime")
                    break
                if not self._open_device():
                    continue
                consecutive_failures = 0

            try:
                raw = self._read_exact(self._frame_bytes, timeout_sec=3.0)
            except Exception:
                raw = b""

            now = time.time()
            if len(raw) != self._frame_bytes:
                if not self._running.is_set() or self._stop_event.is_set():
                    break
                self.logger.warning("Incomplete or timed-out frame from CSI camera (read %d/%d bytes)", len(raw), self._frame_bytes)
                self._connected.clear()
                consecutive_failures += 1
                self._stop_event.wait(0.2)
                continue

            consecutive_failures = 0
            self._frame_id += 1
            self._last_frame_time = now
            frame = np.frombuffer(raw, dtype=np.uint8).copy().reshape((self.height, self.width, 3))

            packet = FramePacket(
                frame_id=self._frame_id,
                timestamp=now,
                image=frame,
                width=self.width,
                height=self.height,
                source_name=self.name,
                is_corrupted=False,
                is_frozen=False,
            )

            if self._frame_queue.full():
                try:
                    self._frame_queue.get_nowait()
                    self._dropped_frames += 1
                except queue.Empty:
                    pass

            try:
                self._frame_queue.put_nowait(packet)
            except queue.Full:
                self._dropped_frames += 1

    def start(self, max_retries: Optional[int] = None, retry_delay: Optional[float] = None) -> bool:
        if self._running.is_set():
            return True
        if self._thread and self._thread.is_alive():
            return False
        self._stop_event.clear()
        self._running.set()

        retries = max_retries or self.max_init_retries
        delay = retry_delay or self.init_retry_delay_sec

        connected = False
        for attempt in range(1, retries + 1):
            self.logger.info("Connecting to CSI camera sensor-id %d (attempt %d/%d)...", self.sensor_id, attempt, retries)
            if self._open_device():
                connected = True
                break

            self.logger.warning("CSI camera open failed on attempt %d/%d. Waiting %.1fs...", attempt, retries, delay)
            if attempt >= 2 and attempt % 2 == 0:
                self._restart_nvargus_daemon()

            if self._stop_event.wait(delay):
                break

        if not connected:
            self.logger.critical("Failed to access CSI camera after %d recovery attempts.", retries)
            self._running.clear()
            self._trigger_system_reboot("Camera hardware could not be initialized at startup")
            return False

        self._thread = threading.Thread(target=self._capture_loop, name=f"CSICap_{self.name}", daemon=True)
        self._thread.start()
        return self._connected.is_set()

    def stop(self) -> None:
        self._running.clear()
        self._stop_event.set()
        self._connected.clear()
        if self._proc is not None:
            try:
                # Send SIGINT first so gst-launch-1.0 emits EOS and cleanly destroys Argus CaptureSession
                self._proc.send_signal(signal.SIGINT)
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def read(self, timeout: float = 1.0) -> Optional[FramePacket]:
        try:
            return self._apply_zoom_to_packet(self._frame_queue.get(timeout=timeout))
        except queue.Empty:
            return None

    def is_connected(self) -> bool:
        return self._connected.is_set()

    def get_stats(self) -> dict[str, Any]:
        z = self.get_digital_zoom_status()
        return {
            "source_name": self.name,
            "connected": self.is_connected(),
            "frame_id": self._frame_id,
            "dropped_frames": self._dropped_frames,
            "last_frame_timestamp": self._last_frame_time,
            "queue_depth": self._frame_queue.qsize(),
            "digital_zoom": z["zoom_level"],
            "digital_pan_x": z["pan_x"],
            "digital_pan_y": z["pan_y"],
        }


class PiLibcameraVideoSource(VideoSource):
    """MIPI CSI video source for Raspberry Pi 5 / Pi 4 using libcamera stack.

    Supports Raspberry Pi Camera Module 3 (Sony IMX708 with VCM autofocus),
    Module 2 (IMX219), HQ Camera (IMX477), and Global Shutter Camera (IMX296)
    on both CAM0 (sensor_id=0) and CAM1 (sensor_id=1) CSI ports.

    Backends (in auto priority order):
      1. picamera2   - Native Python libcamera/PiSP interface (zero pipe overhead + AF control)
      2. rpicam      - rpicam-vid / libcamera-vid raw YUV420 stdout pipe (venv-independent)
      3. gstreamer   - gst-launch-1.0 libcamerasrc BGR pipe fallback
    """

    _AWB_MODES = {
        1: "auto",
        2: "tungsten",
        3: "fluorescent",
        4: "indoor",
        5: "daylight",
        6: "cloudy",
    }

    def __init__(
        self,
        sensor_id: int = 0,
        name: str = "picam_libcamera",
        width: int = 1280,
        height: int = 720,
        target_fps: int = 25,
        fps: Optional[int] = None,
        flip_method: int = 0,
        wbmode: int = 1,
        contrast: float = 1.0,
        brightness: float = 0.0,
        saturation: float = 1.0,
        autofocus_mode: str = "continuous",
        backend: str = "auto",
        queue_size: int = 2,
        max_init_retries: int = 5,
        init_retry_delay_sec: float = 1.5,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.sensor_id = max(0, int(sensor_id))
        self.name = name
        # Even dimensions required for YUV420/libcamera video pipelines
        self.width = max(64, int(width) - (int(width) % 2))
        self.height = max(64, int(height) - (int(height) % 2))
        self.target_fps = max(1, int(fps if fps is not None else target_fps))
        self.flip_method = int(flip_method)
        self.wbmode = int(wbmode)
        self.contrast = float(contrast)
        self.brightness = float(brightness)
        self.saturation = float(saturation)
        self.autofocus_mode = str(autofocus_mode or "continuous").lower()
        self.backend = self._normalize_backend(backend)
        self.queue_size = max(1, int(queue_size))
        self.max_init_retries = max(1, int(max_init_retries))
        self.init_retry_delay_sec = max(0.2, float(init_retry_delay_sec))
        self.logger = logger or logging.getLogger(__name__)

        self._frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=self.queue_size)
        self._running = threading.Event()
        self._stop_event = threading.Event()
        self._connected = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._picam2: Any = None
        self._picam2_lock = threading.Lock()

        self._active_backend: str = "none"
        self.autofocus_supported: bool = False
        self._lens_position: float = 1.0
        self._frame_id = 0
        self._last_frame_time = 0.0
        self._dropped_frames = 0
        self._reconnect_count = 0

    @staticmethod
    def _normalize_backend(backend: str) -> str:
        b = str(backend or "auto").strip().lower()
        if b in ("libcamera", "rpicam-vid", "libcamera-vid"):
            return "rpicam"
        if b in ("gstreamer_libcamera", "libcamerasrc", "gst"):
            return "gstreamer"
        if b in ("picamera2", "rpicam", "gstreamer", "auto"):
            return b
        return "auto"

    def _candidate_backends(self) -> list[str]:
        if self.backend != "auto":
            return [self.backend]
        return ["picamera2", "rpicam", "gstreamer"]

    def _awb_name(self) -> str:
        return self._AWB_MODES.get(self.wbmode, "auto")

    def _flip_flags(self) -> tuple[bool, bool]:
        # Matches Jetson/GStreamer convention: 2=rotate-180, 4=hflip, 6=vflip
        if self.flip_method == 2:
            return True, True
        if self.flip_method == 4:
            return True, False
        if self.flip_method == 6:
            return False, True
        return False, False

    def _close_active_handles(self) -> None:
        with self._picam2_lock:
            picam = self._picam2
            self._picam2 = None
        if picam is not None:
            for fn in ("stop", "close"):
                method = getattr(picam, fn, None)
                if callable(method):
                    try:
                        method()
                    except Exception:
                        pass

        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass

    def _read_exact(self, num_bytes: int, timeout_sec: float = 3.0) -> bytes:
        if self._proc is None or self._proc.stdout is None:
            return b""
        chunks = []
        remaining = num_bytes
        while remaining > 0 and self._running.is_set():
            has_fileno = False
            try:
                fn = self._proc.stdout.fileno()
                has_fileno = isinstance(fn, int) and fn >= 0
            except Exception:
                has_fileno = False

            if has_fileno:
                try:
                    rlist, _, _ = select.select([self._proc.stdout], [], [], timeout_sec)
                    if not rlist:
                        break
                except Exception:
                    pass

            try:
                chunk = self._proc.stdout.read(min(remaining, 65536))
            except Exception:
                break
            if not chunk or not isinstance(chunk, (bytes, bytearray)):
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _open_picamera2(self) -> bool:
        try:
            from picamera2 import Picamera2
        except Exception as exc:
            self.logger.debug("Picamera2 unavailable (%s); trying fallback backend.", exc)
            return False

        try:
            cam_infos = Picamera2.global_camera_info()
            if not cam_infos:
                self.logger.warning("Picamera2 found no CSI cameras connected.")
                return False
            if self.sensor_id >= len(cam_infos):
                self.logger.warning(
                    "Requested CSI sensor_id=%d, but only %d camera(s) detected.",
                    self.sensor_id,
                    len(cam_infos),
                )
                return False

            picam = Picamera2(camera_num=self.sensor_id)
            hflip, vflip = self._flip_flags()
            transform = None
            try:
                from libcamera import Transform
                transform = Transform(hflip=int(hflip), vflip=int(vflip))
            except Exception:
                transform = None

            cfg_kwargs: dict[str, Any] = {
                "main": {"size": (self.width, self.height), "format": "RGB888"},
                "buffer_count": 4,
            }
            if transform is not None:
                cfg_kwargs["transform"] = transform

            video_cfg = picam.create_video_configuration(**cfg_kwargs)
            picam.configure(video_cfg)

            ctrl_dict: dict[str, Any] = {}
            cam_ctrls = getattr(picam, "camera_controls", {}) or {}
            if "FrameRate" in cam_ctrls:
                ctrl_dict["FrameRate"] = float(self.target_fps)
            if "Contrast" in cam_ctrls and abs(self.contrast - 1.0) > 0.01:
                ctrl_dict["Contrast"] = max(0.0, min(32.0, self.contrast))
            if "Brightness" in cam_ctrls and abs(self.brightness) > 0.005:
                ctrl_dict["Brightness"] = max(-1.0, min(1.0, self.brightness))
            if "Saturation" in cam_ctrls and abs(self.saturation - 1.0) > 0.01:
                ctrl_dict["Saturation"] = max(0.0, min(32.0, self.saturation))

            try:
                from libcamera import controls as libcam_controls
                awb_enum = getattr(libcam_controls, "AwbModeEnum", None)
                if awb_enum is not None and "AwbMode" in cam_ctrls:
                    awb_attr = {
                        1: "Auto",
                        2: "Tungsten",
                        3: "Fluorescent",
                        4: "Indoor",
                        5: "Daylight",
                        6: "Cloudy",
                    }.get(self.wbmode, "Auto")
                    if hasattr(awb_enum, awb_attr):
                        ctrl_dict["AwbMode"] = getattr(awb_enum, awb_attr)

                af_enum = getattr(libcam_controls, "AfModeEnum", None)
                if af_enum is not None and "AfMode" in cam_ctrls:
                    self.autofocus_supported = True
                    af_map = {
                        "continuous": "Continuous",
                        "auto": "Auto",
                        "manual": "Manual",
                    }
                    af_attr = af_map.get(self.autofocus_mode, "Continuous")
                    if hasattr(af_enum, af_attr):
                        ctrl_dict["AfMode"] = getattr(af_enum, af_attr)
            except Exception:
                pass

            if ctrl_dict:
                try:
                    picam.set_controls(ctrl_dict)
                except Exception as ctrl_exc:
                    self.logger.debug("Non-fatal Picamera2 control notice: %s", ctrl_exc)

            picam.start()
            first = picam.capture_array("main")
            frame = self._normalize_picam_array(first)
            if frame is None:
                picam.stop()
                picam.close()
                return False

            with self._picam2_lock:
                self._picam2 = picam
            self._active_backend = "picamera2"
            self._connected.set()
            self._enqueue_raw_frame(frame)
            self.logger.info(
                "Pi CSI camera %d opened via Picamera2 (%dx%d @ %d FPS, AF=%s)",
                self.sensor_id,
                self.width,
                self.height,
                self.target_fps,
                self.autofocus_supported,
            )
            return True
        except Exception as exc:
            self.logger.warning("Picamera2 init failed for CAM%d: %s", self.sensor_id, exc)
            try:
                picam.stop()
            except Exception:
                pass
            try:
                picam.close()
            except Exception:
                pass
            return False

    def _normalize_picam_array(self, arr: Any) -> Optional[np.ndarray]:
        if arr is None:
            return None
        frame = np.asarray(arr)
        if frame.size == 0 or frame.ndim < 2:
            return None
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = frame[:, :, :3].copy()
        elif not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        else:
            frame = frame.copy()
        return frame

    def _open_rpicam(self) -> bool:
        exe = shutil.which("rpicam-vid") or shutil.which("libcamera-vid")
        if not exe:
            return False

        hflip, vflip = self._flip_flags()
        cmd = [
            exe,
            "--camera", str(self.sensor_id),
            "--codec", "yuv420",
            "-t", "0",
            "--width", str(self.width),
            "--height", str(self.height),
            "--framerate", str(self.target_fps),
            "--awb", self._awb_name(),
            "--nopreview",
            "--flush",
            "-o", "-",
        ]
        if hflip:
            cmd.append("--hflip")
        if vflip:
            cmd.append("--vflip")
        if abs(self.contrast - 1.0) > 0.01:
            cmd.extend(["--contrast", f"{max(0.0, self.contrast):.2f}"])
        if abs(self.brightness) > 0.005:
            cmd.extend(["--brightness", f"{max(-1.0, min(1.0, self.brightness)):.2f}"])
        if abs(self.saturation - 1.0) > 0.01:
            cmd.extend(["--saturation", f"{max(0.0, self.saturation):.2f}"])
        if self.autofocus_mode in ("continuous", "auto", "manual", "default"):
            cmd.extend(["--autofocus-mode", self.autofocus_mode])

        yuv_bytes = (self.width * self.height * 3) // 2
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=yuv_bytes * 2,
            )
            raw = self._read_exact(yuv_bytes, timeout_sec=5.0)
            if len(raw) == yuv_bytes:
                yuv = np.frombuffer(raw, dtype=np.uint8).reshape((self.height * 3 // 2, self.width))
                frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                self._active_backend = Path(exe).name
                self._connected.set()
                self._enqueue_raw_frame(frame)
                self.logger.info(
                    "Pi CSI camera %d opened via %s (%dx%d @ %d FPS)",
                    self.sensor_id,
                    self._active_backend,
                    self.width,
                    self.height,
                    self.target_fps,
                )
                return True
        except Exception as exc:
            self.logger.warning("Failed starting %s pipeline: %s", exe, exc)

        self._close_active_handles()
        return False

    def _open_gstreamer(self) -> bool:
        gst_bin = shutil.which("gst-launch-1.0")
        if not gst_bin:
            return False

        hflip, vflip = self._flip_flags()
        cmd = [
            gst_bin, "-q",
            "libcamerasrc", "!",
            f"video/x-raw,width={self.width},height={self.height},framerate={self.target_fps}/1", "!",
        ]
        if hflip and vflip:
            cmd.extend(["videoflip", "method=rotate-180", "!"])
        elif hflip:
            cmd.extend(["videoflip", "method=horizontal-flip", "!"])
        elif vflip:
            cmd.extend(["videoflip", "method=vertical-flip", "!"])

        if abs(self.contrast - 1.0) > 0.01 or abs(self.brightness) > 0.005 or abs(self.saturation - 1.0) > 0.01:
            cmd.extend([
                "videobalance",
                f"contrast={self.contrast}",
                f"brightness={self.brightness}",
                f"saturation={self.saturation}",
                "!",
            ])
        cmd.extend(["videoconvert", "!", "video/x-raw,format=BGR", "!", "fdsink", "fd=1"])

        bgr_bytes = self.width * self.height * 3
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=bgr_bytes * 2,
            )
            raw = self._read_exact(bgr_bytes, timeout_sec=5.0)
            if len(raw) == bgr_bytes:
                frame = np.frombuffer(raw, dtype=np.uint8).copy().reshape((self.height, self.width, 3))
                self._active_backend = "gstreamer_libcamerasrc"
                self._connected.set()
                self._enqueue_raw_frame(frame)
                self.logger.info(
                    "Pi CSI camera %d opened via GStreamer libcamerasrc (%dx%d @ %d FPS)",
                    self.sensor_id,
                    self.width,
                    self.height,
                    self.target_fps,
                )
                return True
        except Exception as exc:
            self.logger.warning("Failed starting GStreamer libcamerasrc pipeline: %s", exc)

        self._close_active_handles()
        return False

    def _open_device(self) -> bool:
        self._close_active_handles()
        for candidate in self._candidate_backends():
            if candidate == "picamera2" and self._open_picamera2():
                return True
            if candidate == "rpicam" and self._open_rpicam():
                return True
            if candidate == "gstreamer" and self._open_gstreamer():
                return True
        self._connected.clear()
        self.logger.warning("Failed to open Raspberry Pi CSI camera CAM%d (tried: %s)", self.sensor_id, ", ".join(self._candidate_backends()))
        return False

    def _enqueue_raw_frame(self, frame: np.ndarray) -> None:
        now = time.time()
        self._frame_id += 1
        self._last_frame_time = now
        packet = FramePacket(
            frame_id=self._frame_id,
            timestamp=now,
            image=frame,
            width=frame.shape[1],
            height=frame.shape[0],
            source_name=self.name,
            is_corrupted=False,
            is_frozen=False,
        )
        if self._frame_queue.full():
            try:
                self._frame_queue.get_nowait()
                self._dropped_frames += 1
            except queue.Empty:
                pass
        try:
            self._frame_queue.put_nowait(packet)
        except queue.Full:
            self._dropped_frames += 1

    def _capture_loop(self) -> None:
        try:
            self._capture_frames()
        except Exception:
            self.logger.exception("Pi CSI acquisition worker failed")
        finally:
            self._connected.clear()
            self._running.clear()
            self._close_active_handles()

    def _capture_frames(self) -> None:
        yuv_bytes = (self.width * self.height * 3) // 2
        bgr_bytes = self.width * self.height * 3
        reconnect_delay = 1.0

        while self._running.is_set():
            if not self._connected.is_set():
                if self._stop_event.wait(reconnect_delay):
                    break
                self._reconnect_count += 1
                if self._open_device():
                    reconnect_delay = 1.0
                else:
                    reconnect_delay = min(15.0, reconnect_delay * 1.5)
                continue

            if self._active_backend == "picamera2":
                with self._picam2_lock:
                    picam = self._picam2
                if picam is None:
                    self._connected.clear()
                    continue
                try:
                    arr = picam.capture_array("main")
                    frame = self._normalize_picam_array(arr)
                    if frame is None:
                        self._connected.clear()
                        continue
                    self._enqueue_raw_frame(frame)
                except Exception as exc:
                    if not self._running.is_set():
                        break
                    self.logger.warning("Picamera2 read error (%s); reconnecting...", exc)
                    self._connected.clear()
                continue

            if self._proc is None or self._proc.poll() is not None:
                self._connected.clear()
                continue

            is_yuv = self._active_backend in ("rpicam-vid", "libcamera-vid")
            expected = yuv_bytes if is_yuv else bgr_bytes
            raw = self._read_exact(expected, timeout_sec=3.0)
            if len(raw) != expected:
                if not self._running.is_set() or self._stop_event.is_set():
                    break
                self.logger.warning("Incomplete frame from %s (%d/%d bytes); reconnecting...", self._active_backend, len(raw), expected)
                self._connected.clear()
                continue

            if is_yuv:
                yuv = np.frombuffer(raw, dtype=np.uint8).reshape((self.height * 3 // 2, self.width))
                frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
            else:
                frame = np.frombuffer(raw, dtype=np.uint8).copy().reshape((self.height, self.width, 3))
            self._enqueue_raw_frame(frame)

    def trigger_autofocus(self) -> bool:
        """Triggers hardware VCM autofocus cycle when supported (e.g., Pi Cam Module 3 IMX708)."""
        with self._picam2_lock:
            picam = self._picam2
        if picam is None or not self.autofocus_supported:
            return False
        try:
            if hasattr(picam, "autofocus_cycle"):
                try:
                    picam.autofocus_cycle(wait=False)
                except TypeError:
                    picam.autofocus_cycle()
                return True
            from libcamera import controls as libcam_controls
            picam.set_controls({
                "AfMode": libcam_controls.AfModeEnum.Auto,
                "AfTrigger": libcam_controls.AfTriggerEnum.Start,
            })
            return True
        except Exception as exc:
            self.logger.debug("Autofocus trigger failed: %s", exc)
            return False

    def nudge_focus(self, delta_dioptres: float) -> Optional[float]:
        """Adjusts manual LensPosition in dioptres (0.0=infinity, 10.0=macro)."""
        with self._picam2_lock:
            picam = self._picam2
        if picam is None or not self.autofocus_supported:
            return None
        try:
            from libcamera import controls as libcam_controls
            self._lens_position = round(max(0.0, min(10.0, self._lens_position + float(delta_dioptres))), 2)
            picam.set_controls({
                "AfMode": libcam_controls.AfModeEnum.Manual,
                "LensPosition": self._lens_position,
            })
            return self._lens_position
        except Exception as exc:
            self.logger.debug("Manual focus nudge failed: %s", exc)
            return None

    def focus_near(self) -> Optional[float]:
        return self.nudge_focus(+0.5)

    def focus_far(self) -> Optional[float]:
        return self.nudge_focus(-0.5)

    def start(self, max_retries: Optional[int] = None, retry_delay: Optional[float] = None) -> bool:
        if self._running.is_set():
            return True
        if self._thread and self._thread.is_alive():
            return False
        self._stop_event.clear()
        self._running.set()

        retries = max_retries or self.max_init_retries
        delay = retry_delay or self.init_retry_delay_sec
        connected = False
        for attempt in range(1, retries + 1):
            self.logger.info("Connecting to Pi CSI camera CAM%d (attempt %d/%d)...", self.sensor_id, attempt, retries)
            if self._open_device():
                connected = True
                break
            if self._stop_event.wait(delay):
                break

        if not connected:
            self._running.clear()
            return False

        self._thread = threading.Thread(target=self._capture_loop, name=f"PiCSICap_{self.name}", daemon=True)
        self._thread.start()
        return self._connected.is_set()

    def stop(self) -> None:
        self._running.clear()
        self._stop_event.set()
        self._connected.clear()
        self._close_active_handles()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        while True:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                break

    def read(self, timeout: float = 1.0) -> Optional[FramePacket]:
        try:
            return self._apply_zoom_to_packet(self._frame_queue.get(timeout=timeout))
        except queue.Empty:
            return None

    def is_connected(self) -> bool:
        return self._connected.is_set()

    def get_stats(self) -> dict[str, Any]:
        z = self.get_digital_zoom_status()
        return {
            "source_name": self.name,
            "backend": self._active_backend,
            "connected": self.is_connected(),
            "frame_id": self._frame_id,
            "dropped_frames": self._dropped_frames,
            "reconnect_count": self._reconnect_count,
            "last_frame_timestamp": self._last_frame_time,
            "queue_depth": self._frame_queue.qsize(),
            "autofocus_supported": self.autofocus_supported,
            "digital_zoom": z["zoom_level"],
            "digital_pan_x": z["pan_x"],
            "digital_pan_y": z["pan_y"],
        }


PiCSIVideoSource = PiLibcameraVideoSource


class FileVideoSource(VideoSource):
    """File replay through a bounded FFmpeg pipe with exact frame accounting."""

    def __init__(self, file_path: str, name: str = "recorded_file", loop: bool = True,
                 real_time: bool = True, logger=None, start_frame: int = 0,
                 decoder_threads: int = 0) -> None:
        self.file_path, self.name = file_path, name
        self.loop, self.real_time = loop, real_time
        self.logger = logger or logging.getLogger(__name__)
        self.start_frame, self.decoder_threads = start_frame, decoder_threads
        self._running = False
        self._frame_id = start_frame
        self._cycle_frame = start_frame
        self._fps, self._frame_interval = 25.0, .04
        self._last_read_time = self._start_timestamp = 0.0
        self._width = self._height = self._expected_frames = self._frame_bytes = 0
        self._dec_proc = None
        self.exhausted = False

    def _stop_decoder(self):
        process, self._dec_proc = self._dec_proc, None
        if process is None:
            return
        try:
            if process.stdout:
                process.stdout.close()
            if process.stderr:
                process.stderr.close()
        finally:
            try:
                process.wait(timeout=2)
            except Exception:
                process.kill()
                process.wait(timeout=2)

    def _start_decoder(self, start_frame):
        import shutil
        import subprocess
        import imageio_ffmpeg
        self._stop_decoder()
        ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
        command = [ffmpeg_exe, "-hide_banner", "-loglevel", "error",
                   "-threads", str(self.decoder_threads or 2), "-i", self.file_path,
                   "-map", "0:v:0", "-an"]
        if start_frame:
            command += ["-vf", "select=gte(n\\," + str(start_frame) + ")"]
        command += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-threads", str(self.decoder_threads or 2), "pipe:1"]
        self._dec_proc = subprocess.Popen(command, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, bufsize=0,
                                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self._cycle_frame = start_frame

    def start(self) -> bool:
        self.stop()
        self.exhausted = False
        self._frame_id = self.start_frame
        self._last_read_time = 0.0
        self._start_timestamp = time.time()
        options = [cv2.CAP_PROP_N_THREADS, self.decoder_threads or 2] if hasattr(cv2, "CAP_PROP_N_THREADS") else []
        probe = cv2.VideoCapture(self.file_path, cv2.CAP_FFMPEG, options) if options else cv2.VideoCapture(self.file_path)
        try:
            if not probe.isOpened():
                self.logger.error("Failed to open video file: %s", self.file_path)
                return False
            self._fps = probe.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(self._fps) or self._fps <= 0:
                self.logger.warning("Invalid file FPS metadata; using 25 FPS")
                self._fps = 25.0
            self._frame_interval = 1.0 / self._fps
            self._width, self._height = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)), int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._expected_frames = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            probe.release()
        if self._width <= 0 or self._height <= 0:
            raise ValueError("Invalid video dimensions")
        if self.start_frame < 0 or (self._expected_frames > 0 and self.start_frame >= self._expected_frames):
            raise ValueError("start_frame is outside the video")
        self._frame_bytes = self._width * self._height * 3
        self._start_decoder(self.start_frame)
        self._running = True
        self.logger.info("File replay loaded: %s (%dx%d @ %.3f FPS, %d frames)",
                         self.file_path, self._width, self._height, self._fps, self._expected_frames)
        return True

    def stop(self) -> None:
        self._running = False
        self._stop_decoder()

    def read(self, timeout: float = 1.0):
        if not self._running or self._dec_proc is None:
            return None
        if self.real_time and self._last_read_time:
            delay = self._frame_interval - (time.monotonic() - self._last_read_time)
            if delay > 0:
                time.sleep(delay)
        payload = bytearray(self._frame_bytes)
        view = memoryview(payload)
        received = 0
        while received < self._frame_bytes:
            count = self._dec_proc.stdout.readinto(view[received:])
            if not count:
                break
            received += count
        if received != self._frame_bytes:
            err_msg = ""
            if self._dec_proc.stderr:
                try:
                    err_msg = self._dec_proc.stderr.read().decode("utf-8", errors="ignore").strip()
                except Exception:
                    pass
            code = self._dec_proc.wait(timeout=2)
            if received or code != 0 or (self._expected_frames > 0 and self._cycle_frame < self._expected_frames):
                self._running = False
                detail = f": {err_msg}" if err_msg else ""
                raise OSError(f"Video decoding stopped at frame {self._frame_id} of {self._expected_frames}; input was not fully processed (decoder exit {code}{detail})")
            if self.loop and self._cycle_frame > 0:
                self._start_decoder(0)
                return self.read(timeout)
            self.exhausted = True
            self._running = False
            return None
        frame = np.frombuffer(payload, dtype=np.uint8).reshape(self._height, self._width, 3)
        self._frame_id += 1
        self._cycle_frame += 1
        self._last_read_time = time.monotonic()
        return self._apply_zoom_to_packet(
            FramePacket(self._frame_id, self._start_timestamp + (self._frame_id - 1) / self._fps,
                        frame, self._width, self._height, self.name)
        )

    def is_connected(self) -> bool:
        return self._running and self._dec_proc is not None and self._dec_proc.poll() in (None, 0)

    def get_stats(self):
        return {"source_name": self.name, "connected": self.is_connected(), "frame_id": self._frame_id,
                "fps": self._fps, "file": self.file_path}


class SyntheticVideoSource(VideoSource):
    """Generates synthetic surveillance frames with configurable motion, illumination, and person targets.
    
    Used for unit testing, CI pipelines, and negative test evaluations without hardware.
    """

    def __init__(
        self,
        name: str = "synthetic_feed",
        width: int = 640,
        height: int = 480,
        fps: int = 25,
        spawn_person: bool = True,
        person_speed_px: float = 4.0,
        simulate_foliage_noise: bool = True,
    ) -> None:
        self.name = name
        self.width = width
        self.height = height
        self.fps = fps
        self.spawn_person = spawn_person
        self.person_speed_px = person_speed_px
        self.simulate_foliage_noise = simulate_foliage_noise

        self._running = False
        self._frame_id = 0
        self._person_x = 50.0
        self._person_y = 200.0
        self._direction = 1.0
        self._brightness_factor = 1.0

    def start(self) -> bool:
        self._running = True
        return True

    def stop(self) -> None:
        self._running = False

    def set_brightness(self, factor: float) -> None:
        """Dynamically adjusts illumination level to test low-light detection."""
        self._brightness_factor = max(0.05, min(2.0, factor))

    def read(self, timeout: float = 1.0) -> Optional[FramePacket]:
        if not self._running:
            return None

        self._frame_id += 1
        now = time.time()

        # Base background: calm courtyard scene
        img = np.full((self.height, self.width, 3), 110, dtype=np.uint8)
        # Ground plane
        cv2.rectangle(img, (0, int(self.height * 0.45)), (self.width, self.height), (75, 80, 85), -1)
        # Sky / wall
        cv2.rectangle(img, (0, 0), (self.width, int(self.height * 0.45)), (140, 140, 150), -1)

        # Foliage noise if enabled (wind-blown leaves simulation in top-right)
        if self.simulate_foliage_noise:
            wind = np.sin(self._frame_id * 0.2) * 5.0
            cx, cy = int(self.width * 0.85 + wind), int(self.height * 0.2)
            cv2.circle(img, (cx, cy), 35, (40, 100, 45), -1)
            cv2.circle(img, (cx + 15, cy + 10), 25, (45, 110, 50), -1)

        # Simulated walking person (torso, head, limbs)
        if self.spawn_person:
            self._person_x += self.person_speed_px * self._direction
            if self._person_x > self.width - 80:
                self._direction = -1.0
            elif self._person_x < 50:
                self._direction = 1.0

            px = int(self._person_x)
            py = int(self._person_y)
            # Head
            cv2.circle(img, (px + 20, py - 15), 14, (180, 190, 200), -1)
            # Body/Torso
            cv2.rectangle(img, (px + 5, py), (px + 35, py + 80), (30, 30, 140), -1)
            # Legs with walking stride
            leg_offset = int(np.sin(self._frame_id * 0.4) * 12)
            cv2.line(img, (px + 12, py + 80), (px + 8 + leg_offset, py + 130), (20, 20, 20), 4)
            cv2.line(img, (px + 28, py + 80), (px + 32 - leg_offset, py + 130), (20, 20, 20), 4)

        # Adjust brightness if configured
        if abs(self._brightness_factor - 1.0) > 0.01:
            img = np.clip(img.astype(np.float32) * self._brightness_factor, 0, 255).astype(np.uint8)

        # Small simulation delay
        time.sleep(1.0 / self.fps)

        return self._apply_zoom_to_packet(
            FramePacket(
                frame_id=self._frame_id,
                timestamp=now,
                image=img,
                width=self.width,
                height=self.height,
                source_name=self.name,
            )
        )

    def is_connected(self) -> bool:
        return self._running

    def get_stats(self) -> dict[str, Any]:
        return {
            "source_name": self.name,
            "connected": self._running,
            "frame_id": self._frame_id,
            "fps": self.fps,
            "brightness_factor": self._brightness_factor,
        }


def create_video_source(config: dict[str, Any], logger: Optional[logging.Logger] = None) -> VideoSource:
    """Factory creating the appropriate video source based on configuration."""
    cam_cfg = config.get("camera", {})
    source_type = cam_cfg.get("type", "siyi").lower()

    if source_type in ("siyi", "rtsp"):
        return RTSPVideoSource(
            url=cam_cfg.get("source", "rtsp://192.168.144.25:8554/main.264"),
            name="siyi_rtsp",
            target_fps=cam_cfg.get("fps", 25),
            queue_size=cam_cfg.get("queue_size", 4),
            frozen_timeout_sec=cam_cfg.get("frozen_frame_timeout_sec", 3.0),
            reconnect_initial_delay=cam_cfg.get("reconnect_initial_delay_sec", 1.0),
            reconnect_max_delay=cam_cfg.get("reconnect_max_delay_sec", 30.0),
            gstreamer_pipeline=cam_cfg.get("gstreamer_pipeline", ""),
            logger=logger,
        )
    elif source_type == "file":
        return FileVideoSource(
            file_path=cam_cfg.get("source", "data/test.mp4"),
            name="file_source",
            loop=cam_cfg.get("loop", False),
            real_time=cam_cfg.get("real_time", True),
            start_frame=cam_cfg.get("start_frame", 0),
            decoder_threads=cam_cfg.get("decoder_threads", 0),
            logger=logger,
        )
    elif source_type == "synthetic":
        return SyntheticVideoSource(
            name="synthetic_source",
            width=cam_cfg.get("width", 640),
            height=cam_cfg.get("height", 480),
            fps=cam_cfg.get("fps", 25),
            spawn_person=True,
        )
    elif source_type in ("usb", "webcam"):
        dev_index = 0
        raw_source = cam_cfg.get("source", 0)
        try:
            dev_index = int(raw_source)
        except (ValueError, TypeError):
            raise ValueError("USB camera.source must be an explicit nonnegative device index")
        if dev_index < 0:
            raise ValueError("USB camera.source must be an explicit nonnegative device index")
        return USBVideoSource(
            device_index=dev_index,
            name=f"usb_cam_{dev_index}",
            width=cam_cfg.get("width", 1280),
            height=cam_cfg.get("height", 720),
            target_fps=cam_cfg.get("fps", 30),
            queue_size=cam_cfg.get("queue_size", 2),
            logger=logger,
        )
    elif source_type in ("csi", "picam", "pi", "nvargus", "imx708", "libcamera", "picamera2", "rpicam"):
        sensor_id = 0
        raw_sensor = cam_cfg.get("sensor_id", 0)
        try:
            sensor_id = int(raw_sensor)
        except (ValueError, TypeError):
            sensor_id = 0

        backend_cfg = str(cam_cfg.get("backend", "")).strip().lower()
        source_hint = str(cam_cfg.get("source", "")).strip().lower()
        use_argus = (
            source_type == "nvargus"
            or backend_cfg == "nvargus"
            or source_hint == "nvarguscamerasrc"
            or (
                is_jetson_platform()
                and source_type not in ("libcamera", "picamera2", "rpicam")
                and backend_cfg not in ("picamera2", "rpicam", "libcamera", "gstreamer", "gstreamer_libcamera")
                and source_hint not in ("libcamera", "picamera2", "rpicam")
            )
        )
        if use_argus:
            return CSIArgusVideoSource(
                sensor_id=sensor_id,
                name=f"csi_cam_{sensor_id}",
                width=cam_cfg.get("width", 1280),
                height=cam_cfg.get("height", 720),
                target_fps=cam_cfg.get("fps", 30),
                flip_method=cam_cfg.get("flip_method", 2),
                wbmode=cam_cfg.get("wbmode", 1),
                contrast=cam_cfg.get("contrast", 1.35),
                brightness=cam_cfg.get("brightness", -0.08),
                saturation=cam_cfg.get("saturation", 1.45),
                isp_saturation=cam_cfg.get("isp_saturation", 1.3),
                queue_size=cam_cfg.get("queue_size", 2),
                logger=logger,
            )

        pi_backend = backend_cfg or (source_type if source_type in ("picamera2", "rpicam") else "auto")
        return PiLibcameraVideoSource(
            sensor_id=sensor_id,
            name=f"csi_cam_{sensor_id}",
            width=cam_cfg.get("width", 1280),
            height=cam_cfg.get("height", 720),
            target_fps=cam_cfg.get("fps", 25),
            flip_method=cam_cfg.get("flip_method", 0),
            wbmode=cam_cfg.get("wbmode", 1),
            contrast=cam_cfg.get("contrast", 1.0),
            brightness=cam_cfg.get("brightness", 0.0),
            saturation=cam_cfg.get("saturation", 1.0),
            autofocus_mode=cam_cfg.get("autofocus_mode", "continuous"),
            backend=pi_backend,
            queue_size=cam_cfg.get("queue_size", 2),
            logger=logger,
        )
    else:
        raise ValueError(f"Unknown camera source type: '{source_type}'")
