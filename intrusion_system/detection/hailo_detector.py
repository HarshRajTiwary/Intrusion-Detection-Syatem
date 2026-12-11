"""High-Performance Hailo NPU Person Detector (Raspberry Pi AI HAT+ 2 / Hailo-10H & Hailo-8)."""

from __future__ import annotations

import atexit
import logging
from pathlib import Path
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

from intrusion_system.detection.person_detector import (
    COCO_CLASS_NAMES,
    Detection,
    DetectionResult,
    PersonDetector,
    apply_motion_guided_slicing,
    classify_threat_label,
    deduplicate_detections_nms,
)
from intrusion_system.monitoring.system_info import parse_model_metadata, read_hardware_telemetry


def _resolve_hef_path(model_path: str) -> Path:
    """Resolves a Hailo HEF model path across repo root, models/, and system /usr/share/hailo-models."""
    candidate = Path(model_path)
    if candidate.is_file():
        return candidate
    for base in (Path("models"), Path("/usr/share/hailo-models")):
        alt = base / candidate.name
        if alt.is_file():
            return alt
    raise FileNotFoundError(
        f"Hailo HEF model not found: {model_path}. "
        "Install 'hailo-models' or place a Hailo-10H .hef file under models/."
    )


class HailoPersonDetector(PersonDetector):
    """Executes compiled YOLO HEF models on Hailo NPU (Hailo-10H AI HAT+ 2 / Hailo-8) via HailoRT."""

    def __init__(
        self,
        model_path: str = "models/yolov11m_h10.hef",
        confidence_threshold: float = 0.35,
        nms_iou_threshold: float = 0.45,
        imgsz: int = 640,
        target_classes: Optional[list[str]] = None,
        max_motion_slices: int = 1,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.confidence_threshold = float(confidence_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.max_motion_slices = int(max_motion_slices)
        self._infer_lock = threading.Lock()
        self._closed = False

        resolved = _resolve_hef_path(model_path)
        self.model_path = str(resolved)

        try:
            import hailo_platform as hp
        except ImportError as exc:
            raise RuntimeError(
                "hailo_platform is not installed. Install hailo-h10-all / python3-h10-hailort."
            ) from exc

        self._hp = hp
        self.class_names = {i: name for i, name in enumerate(COCO_CLASS_NAMES)}
        available_classes = set(COCO_CLASS_NAMES)
        target_classes_input = list(target_classes) if target_classes else []
        self._allow_motion_targets = (
            not target_classes_input
            or any(c.lower() in ("all", "*", "any", "moving_object", "motion_target") for c in target_classes_input)
        )
        if not target_classes_input or any(c.lower() in ("all", "*", "any") for c in target_classes_input):
            self.target_classes = available_classes | {"moving_object", "motion_target"}
        else:
            self.target_classes = {c.lower() for c in target_classes_input}
            unknown = (self.target_classes - {"moving_object", "motion_target"}) - available_classes
            if unknown:
                raise ValueError(f"Target classes absent from model: {', '.join(sorted(unknown))}")

        self._vdevice = None
        self._infer_model = None
        self._configured_ctx = None
        self._configured_model = None
        self._bindings = None
        self._out_buf: Optional[np.ndarray] = None
        self._arch_label = "Hailo NPU"

        try:
            hef = hp.HEF(self.model_path)
            out_infos = hef.get_output_vstream_infos()
            if not out_infos:
                raise RuntimeError(f"HEF '{self.model_path}' has no output vstreams")
            out_info = out_infos[0]
            nms_shape = getattr(out_info, "nms_shape", None)
            self._num_classes = int(getattr(nms_shape, "number_of_classes", 80)) if nms_shape else 80
            self._max_bboxes_per_class = int(getattr(nms_shape, "max_bboxes_per_class", 100)) if nms_shape else 100

            self._vdevice = hp.VDevice()
            try:
                phys_ids = self._vdevice.get_physical_devices_ids()
                if phys_ids:
                    dev = hp.Device(phys_ids[0])
                    arch = str(dev.control.identify().device_architecture)
                    if "10H" in arch.upper():
                        self._arch_label = "Hailo-10H NPU"
                    elif "8L" in arch.upper():
                        self._arch_label = "Hailo-8L NPU"
                    elif "8" in arch.upper():
                        self._arch_label = "Hailo-8 NPU"
                    else:
                        self._arch_label = f"Hailo ({arch})"
            except Exception:
                pass

            self._infer_model = self._vdevice.create_infer_model(self.model_path)
            in_stream = self._infer_model.input()
            out_stream = self._infer_model.output()
            in_shape = tuple(int(v) for v in in_stream.shape)
            if len(in_shape) != 3:
                raise RuntimeError(f"Unexpected Hailo input shape {in_shape}; expected (H, W, C)")
            self.input_height, self.input_width, self.input_channels = in_shape
            self.imgsz = max(self.input_height, self.input_width)
            self.input_shape = [1, self.input_height, self.input_width, self.input_channels]
            self.output_shape = list(int(v) for v in out_stream.shape)

            in_stream.set_format_type(hp.FormatType.UINT8)
            out_stream.set_format_type(hp.FormatType.FLOAT32)
            self._configured_ctx = self._infer_model.configure()
            self._configured_model = self._configured_ctx.__enter__()
            self._bindings = self._configured_model.create_bindings()
            self._out_buf = np.empty(out_stream.shape, dtype=np.float32)
            self._bindings.output().set_buffer(self._out_buf)

            dummy = np.zeros((self.input_height, self.input_width, self.input_channels), dtype=np.uint8)
            self._bindings.input().set_buffer(dummy)
            self._configured_model.run([self._bindings], 10000)
        except Exception:
            self.close()
            raise

        atexit.register(self.close)
        self.logger.info(
            "Hailo NPU model initialized: %s (%dx%d) on %s.",
            self.model_path,
            self.input_width,
            self.input_height,
            self._arch_label,
        )

    def _preprocess_letterbox(self, bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        ih, iw = bgr.shape[:2]
        scale = min(self.input_width / float(iw), self.input_height / float(ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        pad_x = (self.input_width - nw) // 2
        pad_y = (self.input_height - nh) // 2

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        return np.ascontiguousarray(canvas), scale, pad_x, pad_y

    def _infer_and_parse(
        self,
        bgr: np.ndarray,
        orig_w: int,
        orig_h: int,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
    ) -> list[Detection]:
        crop_h, crop_w = bgr.shape[:2]
        canvas, scale, pad_x, pad_y = self._preprocess_letterbox(bgr)

        with self._infer_lock:
            if self._closed or self._configured_model is None or self._bindings is None or self._out_buf is None:
                raise RuntimeError("HailoPersonDetector has been closed")
            self._bindings.input().set_buffer(canvas)
            self._configured_model.run([self._bindings], 10000)
            raw_out = self._out_buf.copy()

        detections: list[Detection] = []
        total_len = len(raw_out)
        idx = 0
        for cls_id in range(self._num_classes):
            if idx >= total_len:
                break
            count = int(raw_out[idx])
            idx += 1
            class_name = self.class_names.get(cls_id, str(cls_id)).lower()
            if count > 0 and class_name in self.target_classes:
                threat_cat, col = classify_threat_label(class_name, cls_id)
                valid_count = min(count, self._max_bboxes_per_class)
                for j in range(valid_count):
                    base = idx + (j * 5)
                    if base + 5 > total_len:
                        break
                    y1_n, x1_n, y2_n, x2_n, score = raw_out[base : base + 5]
                    conf = float(score)
                    if conf < self.confidence_threshold:
                        continue
                    bx1 = (float(x1_n) * self.input_width - pad_x) / scale
                    by1 = (float(y1_n) * self.input_height - pad_y) / scale
                    bx2 = (float(x2_n) * self.input_width - pad_x) / scale
                    by2 = (float(y2_n) * self.input_height - pad_y) / scale

                    fx1 = max(0.0, min(float(orig_w), offset_x + max(0.0, min(float(crop_w), bx1))))
                    fy1 = max(0.0, min(float(orig_h), offset_y + max(0.0, min(float(crop_h), by1))))
                    fx2 = max(0.0, min(float(orig_w), offset_x + max(0.0, min(float(crop_w), bx2))))
                    fy2 = max(0.0, min(float(orig_h), offset_y + max(0.0, min(float(crop_h), by2))))
                    if fx2 > fx1 + 4 and fy2 > fy1 + 4:
                        detections.append(
                            Detection(
                                bbox=(fx1, fy1, fx2, fy2),
                                confidence=conf,
                                class_name=class_name,
                                class_id=cls_id,
                                threat_category=threat_cat,
                                color=col,
                            )
                        )
            idx += self._max_bboxes_per_class * 5
        return detections

    def detect(self, frame: np.ndarray, motion_rois: Optional[list[Any]] = None) -> DetectionResult:
        started = time.perf_counter()
        h, w = frame.shape[:2]

        detections = self._infer_and_parse(frame, w, h)
        if motion_rois and self.max_motion_slices > 0:
            detections.extend(
                apply_motion_guided_slicing(
                    frame=frame,
                    detections=detections,
                    motion_rois=motion_rois,
                    max_motion_slices=self.max_motion_slices,
                    infer_crop_fn=lambda crop, px1, py1, _scale: self._infer_and_parse(
                        crop, w, h, offset_x=px1, offset_y=py1
                    ),
                    emit_motion_fallback=getattr(self, "_allow_motion_targets", False),
                )
            )
        detections = deduplicate_detections_nms(detections, self.nms_iou_threshold)

        elapsed = (time.perf_counter() - started) * 1000.0
        return DetectionResult(detections=detections, inference_ms=elapsed, backend_used="hailo")

    def get_info(self) -> dict[str, Any]:
        meta = parse_model_metadata(self.model_path, "hailo")
        hw = read_hardware_telemetry()
        host_model = hw.get("device_model") or "Raspberry Pi 5"
        return {
            "backend": "hailo",
            "backend_label": self._arch_label,
            "model_name": meta["model_name"],
            "model_family": meta["model_family"],
            "precision": meta["precision"],
            "model_path": self.model_path,
            "device": f"{host_model} ({self._arch_label})",
            "imgsz": self.imgsz,
            "input_shape": self.input_shape,
            "output_shape": self.output_shape,
            "confidence": self.confidence_threshold,
            "nms_iou": self.nms_iou_threshold,
            "target_classes": sorted(self.target_classes),
            "max_motion_slices": self.max_motion_slices,
        }

    def close(self) -> None:
        with self._infer_lock:
            if self._closed:
                return
            self._closed = True
            ctx, self._configured_ctx = self._configured_ctx, None
            self._configured_model = None
            self._bindings = None
            self._out_buf = None
            if ctx is not None:
                try:
                    ctx.__exit__(None, None, None)
                except Exception:
                    pass
            vdev, self._vdevice = self._vdevice, None
            if vdev is not None:
                try:
                    vdev.release()
                except Exception:
                    pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
