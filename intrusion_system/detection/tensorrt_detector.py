"""High-Performance TensorRT FP16 Person Detector for NVIDIA Jetson."""
from __future__ import annotations

import atexit
import json
import logging
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Optional
import uuid

import cv2
import numpy as np

from intrusion_system.detection.person_detector import (
    Detection,
    DetectionResult,
    PersonDetector,
    THREAT_CATEGORY_MAP,
)
from intrusion_system.monitoring.system_info import parse_model_metadata, read_hardware_telemetry


class TensorRTPersonDetector(PersonDetector):
    """Executes TensorRT FP16 engine on NVIDIA Jetson GPU (Tegra X1 / TX2 / Xavier / Orin).
    
    Provides 20x-30x acceleration over CPU inference (15-20 ms vs 400 ms).
    """

    def __init__(
        self,
        engine_path: str = "yolo11n_416_fp16.engine",
        imgsz: int = 416,
        confidence_threshold: float = 0.35,
        nms_iou_threshold: float = 0.45,
        target_classes: Optional[list[str]] = None,
        max_motion_slices: int = 1,
        logger: Optional[logging.Logger] = None,
        fallback_model_path: str = "yolo11n.pt",
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.engine_path = engine_path
        self.imgsz = imgsz
        self.actual_imgsz: Optional[int] = None
        self.input_shape: Optional[list[int]] = None
        self.output_shape: Optional[list[int]] = None
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.target_classes = set(target_classes or ["person"])
        self.max_motion_slices = max_motion_slices
        self.fallback_model_path = fallback_model_path

        self._worker_process: Optional[subprocess.Popen] = None
        self._sock: Optional[socket.socket] = None
        self._sock_path = f"/tmp/intrusion_trt_{uuid.uuid4().hex[:8]}.sock"
        self._is_alive = False

        if not Path(engine_path).is_file():
            raise FileNotFoundError(f"TensorRT engine not found at: {engine_path}")

        self._start_worker()
        atexit.register(self.close)

    def _find_trt_python(self) -> str:
        candidates = [
            "/usr/bin/python3.6",
            "/usr/bin/python3",
        ]
        for c in candidates:
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
        return sys.executable

    def _start_worker(self) -> None:
        python_bin = self._find_trt_python()
        worker_script = str(Path(__file__).parent / "trt_worker.py")
        
        env = os.environ.copy()
        env["OPENBLAS_CORETYPE"] = "ARMV8"

        classes_arg = list(self.target_classes)

        cmd = [
            python_bin,
            worker_script,
            "--socket", self._sock_path,
            "--engine", self.engine_path,
            "--imgsz", str(self.imgsz),
            "--conf", str(self.confidence_threshold),
            "--nms", str(self.nms_iou_threshold),
            "--classes", *classes_arg,
        ]

        self.logger.info("Spawning TensorRT worker on GPU using %s...", python_bin)
        self._worker_process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=os.setsid if hasattr(os, "setsid") else None,
        )

        # Wait for worker socket to become active
        start_wait = time.perf_counter()
        connected = False
        while time.perf_counter() - start_wait < 25.0:
            if os.path.exists(self._sock_path):
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(self._sock_path)
                    self._sock = s
                    connected = True
                    break
                except (socket.error, OSError):
                    time.sleep(0.2)
            else:
                # Check if process died
                if self._worker_process.poll() is not None:
                    _, err = self._worker_process.communicate()
                    raise RuntimeError(f"TRT worker failed to start: {err.decode('utf-8', errors='ignore')}")
                time.sleep(0.2)

        if not connected:
            self.close()
            raise TimeoutError("Timed out waiting for TensorRT worker socket to open.")

        # Ping worker
        req = json.dumps({"cmd": "ping"}).encode("utf-8")
        self._sock.sendall(struct.pack("!I", len(req)) + req)
        resp_len_raw = self._recv_exact(4)
        if not resp_len_raw:
            raise RuntimeError("Failed to receive ping response from TRT worker")
        resp_len = struct.unpack("!I", resp_len_raw)[0]
        resp_data = json.loads(self._recv_exact(resp_len).decode("utf-8"))
        if resp_data.get("status") != "pong":
            raise RuntimeError(f"Invalid ping response from TRT worker: {resp_data}")

        if resp_data.get("imgsz"):
            self.actual_imgsz = int(resp_data["imgsz"])
            self.imgsz = self.actual_imgsz
        self.input_shape = resp_data.get("input_shape")
        self.output_shape = resp_data.get("output_shape")

        self._is_alive = True
        self.logger.info("TensorRT GPU worker connected and ready! (Engine: %s, imgsz: %d)",
                         self.engine_path, self.imgsz)

    def _recv_exact(self, num_bytes: int) -> Optional[bytes]:
        buf = bytearray(num_bytes)
        view = memoryview(buf)
        rec = 0
        while rec < num_bytes:
            chunk = self._sock.recv_into(view[rec:])
            if not chunk:
                return None
            rec += chunk
        return bytes(buf)

    def detect(self, frame: np.ndarray, motion_rois: Optional[list[Any]] = None) -> DetectionResult:
        started = time.perf_counter()
        if not self._is_alive or self._sock is None:
            raise RuntimeError("TensorRT worker is not active.")

        h, w = frame.shape[:2]
        
        # 1. Full-frame inference (Pre-resized to imgsz for 9x IPC socket speedup)
        if (w, h) != (self.imgsz, self.imgsz):
            send_frame = cv2.resize(frame, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            send_w, send_h = self.imgsz, self.imgsz
        else:
            send_frame = frame
            send_w, send_h = w, h

        req_meta = {
            "cmd": "detect",
            "width": send_w,
            "height": send_h,
            "orig_w": w,
            "orig_h": h,
        }
        meta_bytes = json.dumps(req_meta).encode("utf-8")
        raw_frame = np.ascontiguousarray(send_frame).tobytes()

        try:
            self._sock.sendall(struct.pack("!I", len(meta_bytes)) + meta_bytes + raw_frame)
            resp_len_raw = self._recv_exact(4)
            if not resp_len_raw:
                raise ConnectionResetError("TRT worker closed connection")
            resp_len = struct.unpack("!I", resp_len_raw)[0]
            resp = json.loads(self._recv_exact(resp_len).decode("utf-8"))
        except Exception as e:
            self.logger.error("Error communicating with TRT worker: %s", e)
            self._is_alive = False
            raise e

        trt_infer_ms = float(resp.get("infer_ms", 0.0))
        raw_detections = resp.get("detections", [])

        detections: list[Detection] = []
        for d in raw_detections:
            cls_name = d["class_name"].lower()
            cls_id = int(d["class_id"])
            conf = float(d["confidence"])
            bx1, by1, bx2, by2 = d["bbox"]

            if cls_name in THREAT_CATEGORY_MAP:
                threat_cat, col = THREAT_CATEGORY_MAP[cls_name]
            elif cls_id == 0:
                threat_cat, col = ("human", (0, 30, 255))
            elif any(v in cls_name for v in ("car", "truck", "bus", "bike", "vehicle")):
                threat_cat, col = ("vehicle", (255, 220, 0))
            else:
                threat_cat, col = ("object", (255, 200, 50))

            detections.append(
                Detection(
                    bbox=(bx1, by1, bx2, by2),
                    confidence=conf,
                    class_name=cls_name,
                    class_id=cls_id,
                    threat_category=threat_cat,
                    color=col,
                )
            )

        # 2. High-Resolution Motion Slices (if requested and candidates exist)
        if motion_rois and self.max_motion_slices > 0:
            uncovered_rois = []
            for m in sorted(motion_rois, key=lambda x: x.area, reverse=True):
                if m.w >= w * 0.85 or m.h >= h * 0.85:
                    continue
                covered = False
                for d in detections:
                    if (max(float(m.x), d.x1) < min(float(m.x + m.w), d.x2) and
                        max(float(m.y), d.y1) < min(float(m.y + m.h), d.y2)):
                        covered = True
                        break
                if not covered:
                    uncovered_rois.append(m)
                if len(uncovered_rois) >= self.max_motion_slices:
                    break

            for m in uncovered_rois:
                mx, my, mw, mh = m.x, m.y, m.w, m.h
                pad_w = int(max(mw * 0.40, 40.0))
                pad_h = int(max(mh * 0.40, 40.0))
                px1 = max(0, mx - pad_w)
                py1 = max(0, my - pad_h)
                px2 = min(w, mx + mw + pad_w)
                py2 = min(h, my + mh + pad_h)

                crop = frame[py1:py2, px1:px2]
                ch, cw = crop.shape[:2]
                if ch >= 16 and cw >= 16:
                    crop_meta = {
                        "cmd": "detect",
                        "width": cw,
                        "height": ch,
                        "orig_w": cw,
                        "orig_h": ch,
                    }
                    crop_meta_bytes = json.dumps(crop_meta).encode("utf-8")
                    crop_bytes = np.ascontiguousarray(crop).tobytes()
                    try:
                        self._sock.sendall(struct.pack("!I", len(crop_meta_bytes)) + crop_meta_bytes + crop_bytes)
                        c_resp_len_raw = self._recv_exact(4)
                        if c_resp_len_raw:
                            c_resp_len = struct.unpack("!I", c_resp_len_raw)[0]
                            c_resp = json.loads(self._recv_exact(c_resp_len).decode("utf-8"))
                            for cd in c_resp.get("detections", []):
                                cx1, cy1, cx2, cy2 = cd["bbox"]
                                fx1 = px1 + cx1
                                fy1 = py1 + cy1
                                fx2 = px1 + cx2
                                fy2 = py1 + cy2
                                detections.append(
                                    Detection(
                                        bbox=(fx1, fy1, fx2, fy2),
                                        confidence=float(cd["confidence"]),
                                        class_name=cd["class_name"].lower(),
                                        class_id=int(cd["class_id"]),
                                        threat_category="human" if cd["class_id"] == 0 else "object",
                                        color=(0, 30, 255) if cd["class_id"] == 0 else (255, 200, 50),
                                    )
                                )
                    except Exception:
                        pass

        # 3. Clean NMS across detections
        if len(detections) > 1:
            detections.sort(key=lambda d: d.confidence, reverse=True)
            kept: list[Detection] = []
            for d in detections:
                suppress = False
                for kd in kept:
                    if d.class_name != kd.class_name:
                        continue
                    ix1 = max(d.x1, kd.x1)
                    iy1 = max(d.y1, kd.y1)
                    ix2 = min(d.x2, kd.x2)
                    iy2 = min(d.y2, kd.y2)
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        union = (d.width * d.height) + (kd.width * kd.height) - inter
                        if union > 0 and (inter / union) > self.nms_iou_threshold:
                            suppress = True
                            break
                if not suppress:
                    kept.append(d)
            detections = kept

        elapsed = (time.perf_counter() - started) * 1000.0
        return DetectionResult(
            detections=detections,
            inference_ms=trt_infer_ms if trt_infer_ms > 0 else elapsed,
            backend_used="tensorrt_fp16",
        )

    def get_info(self) -> dict[str, Any]:
        meta = parse_model_metadata(self.engine_path, "tensorrt_fp16")
        hw = read_hardware_telemetry()
        device_label = "NVIDIA Tegra X1 (GPU)" if "jetson nano" in hw.get("device_model", "").lower() else f"{hw.get('device_model', 'NVIDIA GPU')} (TensorRT)"
        return {
            "backend": "tensorrt_fp16",
            "backend_label": meta["backend_label"],
            "model_name": meta["model_name"],
            "model_family": meta["model_family"],
            "precision": meta["precision"],
            "model_path": self.engine_path,
            "device": device_label,
            "imgsz": self.actual_imgsz or self.imgsz,
            "input_shape": self.input_shape,
            "confidence": self.confidence_threshold,
            "nms_iou": self.nms_iou_threshold,
            "target_classes": sorted(self.target_classes),
            "max_motion_slices": self.max_motion_slices,
        }

    def close(self) -> None:
        self._is_alive = False
        if self._sock:
            try:
                stop_msg = json.dumps({"cmd": "stop"}).encode("utf-8")
                self._sock.sendall(struct.pack("!I", len(stop_msg)) + stop_msg)
                self._sock.close()
            except Exception:
                pass
            self._sock = None

        if self._worker_process:
            try:
                self._worker_process.terminate()
                self._worker_process.wait(timeout=2.0)
            except Exception:
                try:
                    self._worker_process.kill()
                except Exception:
                    pass
            self._worker_process = None

        if os.path.exists(self._sock_path):
            try:
                os.unlink(self._sock_path)
            except OSError:
                pass

    def __del__(self) -> None:
        self.close()
