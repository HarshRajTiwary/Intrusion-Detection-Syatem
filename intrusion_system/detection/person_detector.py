"""Person detection subsystem supporting TensorRT, ONNX Runtime / OpenCV DNN, PyTorch YOLO, and mock engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from typing import Any, Optional

import cv2
import numpy as np

from intrusion_system.monitoring.system_info import parse_model_metadata


THREAT_CATEGORY_MAP: dict[str, tuple[str, tuple[int, int, int]]] = {
    # 1. Humans / Intruders (Vibrant Red)
    "person": ("human", (0, 30, 255)),
    # 2. Animals (Orange)
    "dog": ("animal", (0, 140, 255)),
    "cat": ("animal", (0, 140, 255)),
    "bird": ("flying_object", (255, 0, 220)),
    "horse": ("animal", (0, 140, 255)),
    "sheep": ("animal", (0, 140, 255)),
    "cow": ("animal", (0, 140, 255)),
    "elephant": ("animal", (0, 140, 255)),
    "bear": ("animal", (0, 140, 255)),
    "zebra": ("animal", (0, 140, 255)),
    "giraffe": ("animal", (0, 140, 255)),
    # 3. Flying Objects / Aerial (Magenta)
    "airplane": ("flying_object", (255, 0, 220)),
    "kite": ("flying_object", (255, 0, 220)),
    # 4. Vehicles (Cyan)
    "car": ("vehicle", (255, 220, 0)),
    "motorcycle": ("vehicle", (255, 220, 0)),
    "bus": ("vehicle", (255, 220, 0)),
    "truck": ("vehicle", (255, 220, 0)),
    "bicycle": ("vehicle", (255, 220, 0)),
    "boat": ("vehicle", (255, 220, 0)),
    "train": ("vehicle", (255, 220, 0)),
    "skateboard": ("vehicle", (255, 220, 0)),
    # 5. Weapons / Suspicious items (Crimson)
    "knife": ("threat_item", (0, 0, 255)),
    "scissors": ("threat_item", (0, 0, 255)),
    "backpack": ("threat_item", (0, 180, 255)),
    "suitcase": ("threat_item", (0, 180, 255)),
    "umbrella": ("threat_item", (0, 180, 255)),
    "baseball bat": ("threat_item", (0, 0, 255)),
    # 6. Moving Entities / Dynamic Motion Targets (Amber / Gold)
    "moving_object": ("motion", (0, 215, 255)),
    "motion_target": ("motion", (0, 215, 255)),
}

COCO_CLASS_NAMES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def classify_threat_label(class_name: str, cls_id: int) -> tuple[str, tuple[int, int, int]]:
    """Maps a class label and ID to a (threat_category, BGR color) pair."""
    cname = class_name.lower()
    if cname in THREAT_CATEGORY_MAP:
        return THREAT_CATEGORY_MAP[cname]
    if cls_id == 0:
        return ("human", (0, 30, 255))
    if any(v in cname for v in ("car", "truck", "bus", "bike", "vehicle", "motor", "cart")):
        return ("vehicle", (255, 220, 0))
    if any(a in cname for a in ("dog", "cat", "bird", "horse", "animal")):
        return ("animal", (0, 140, 255))
    return ("object", (255, 200, 50))


@dataclass
class Detection:
    """Represents a single detected intruder or threat entity."""
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) absolute pixel coordinates
    confidence: float
    class_name: str = "person"
    class_id: int = 0
    threat_category: str = "human"
    color: tuple[int, int, int] = (0, 30, 255)

    @property
    def x1(self) -> float:
        return self.bbox[0]

    @property
    def y1(self) -> float:
        return self.bbox[1]

    @property
    def x2(self) -> float:
        return self.bbox[2]

    @property
    def y2(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ground contact point for zone evaluation."""
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])


@dataclass
class DetectionResult:
    """Detection output for a frame."""
    detections: list[Detection]
    inference_ms: float
    backend_used: str


class PersonDetector(ABC):
    """Abstract person detector."""

    @abstractmethod
    def detect(self, frame: np.ndarray, motion_rois: Optional[list[Any]] = None) -> DetectionResult:
        """Runs inference on a BGR image frame and returns detected persons."""
        pass

    @abstractmethod
    def get_info(self) -> dict[str, Any]:
        """Returns detector metadata, model path, and hardware backend."""
        pass


class MockPersonDetector(PersonDetector):
    """Deterministic mock detector for unit testing and offline CI without models."""

    def __init__(self, scheduled_detections: Optional[list[list[Detection]]] = None) -> None:
        self.scheduled_detections = scheduled_detections or []
        self._call_count = 0

    def set_next_detections(self, detections: list[Detection]) -> None:
        self.scheduled_detections = [detections]
        self._call_count = 0

    def detect(self, frame: np.ndarray, motion_rois: Optional[list[Any]] = None) -> DetectionResult:
        started = time.perf_counter()
        if self.scheduled_detections:
            idx = min(self._call_count, len(self.scheduled_detections) - 1)
            dets = self.scheduled_detections[idx]
        else:
            dets = []
        self._call_count += 1
        elapsed = (time.perf_counter() - started) * 1000.0
        return DetectionResult(detections=dets, inference_ms=elapsed, backend_used="mock")

    def get_info(self) -> dict[str, Any]:
        return {
            "backend": "mock",
            "backend_label": "Mock Detector",
            "model_name": "Mock Detector",
            "model_family": "Mock",
            "precision": "N/A",
            "model_path": "mock",
        }


class OpenCVColorDetector(PersonDetector):
    """A lightweight person detector fallback using OpenCV HOG/SVM person detector.
    
    Zero deep-learning dependencies, built into all OpenCV installations including Jetson L4T.
    """

    def __init__(self, confidence_threshold: float = 0.35, imgsz: int = 416) -> None:
        self.confidence_threshold = confidence_threshold
        self.imgsz = imgsz
        if not hasattr(cv2, "HOGDescriptor"):
            raise RuntimeError("This OpenCV build lacks HOG. Install the tested OpenCV 4.x environment.")
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray, motion_rois: Optional[list[Any]] = None) -> DetectionResult:
        started = time.perf_counter()
        h, w = frame.shape[:2]
        scale = min(self.imgsz / float(h), self.imgsz / float(w), 1.0)
        if scale < 1.0:
            resized = cv2.resize(frame, (int(w * scale), int(h * scale)))
        else:
            resized = frame
            scale = 1.0

        # Run OpenCV default person detector
        boxes, weights = self.hog.detectMultiScale(
            resized,
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05,
        )

        detections: list[Detection] = []
        for (bx, by, bw, bh), weight in zip(boxes, weights):
            conf = float(weight[0] if isinstance(weight, (list, np.ndarray)) else weight)
            # Normalize confidence heuristic
            norm_conf = min(1.0, max(0.1, (conf + 1.0) / 2.0))
            if norm_conf >= self.confidence_threshold:
                x1 = float(bx) / scale
                y1 = float(by) / scale
                x2 = float(bx + bw) / scale
                y2 = float(by + bh) / scale
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=norm_conf,
                        class_name="person",
                        class_id=0,
                    )
                )

        elapsed = (time.perf_counter() - started) * 1000.0
        return DetectionResult(detections=detections, inference_ms=elapsed, backend_used="opencv_hog")

    def get_info(self) -> dict[str, Any]:
        return {
            "backend": "opencv_hog",
            "backend_label": "OpenCV HOG+SVM (CPU)",
            "model_name": "OpenCV HOG+SVM",
            "model_family": "HOG",
            "precision": "CPU",
            "imgsz": self.imgsz,
            "model_path": "builtin_hog",
        }



def _roi_covered_by_detections(roi: Any, detections: list[Detection]) -> bool:
    rx1, ry1, rx2, ry2 = float(roi.x), float(roi.y), float(roi.x + roi.w), float(roi.y + roi.h)
    for d in detections:
        if max(rx1, d.x1) < min(rx2, d.x2) and max(ry1, d.y1) < min(ry2, d.y2):
            return True
    return False


def apply_motion_guided_slicing(
    frame: np.ndarray,
    detections: list[Detection],
    motion_rois: Optional[list[Any]],
    max_motion_slices: int,
    infer_crop_fn: Any,
    emit_motion_fallback: bool = True,
) -> list[Detection]:
    """Runs cropped inference on uncovered motion ROIs and optionally falls back to motion targets."""
    if not motion_rois or max_motion_slices <= 0:
        return []
    h, w = frame.shape[:2]
    uncovered_rois = []
    for m in sorted(motion_rois, key=lambda x: x.area, reverse=True):
        if m.w >= w * 0.85 or m.h >= h * 0.85:
            continue
        if not _roi_covered_by_detections(m, detections):
            uncovered_rois.append(m)
        if len(uncovered_rois) >= max_motion_slices:
            break

    extra: list[Detection] = []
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
            scale = max(1.0, 320.0 / max(ch, cw))
            crop_in = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LINEAR) if scale > 1.0 else crop
            slice_dets = infer_crop_fn(crop_in, float(px1), float(py1), scale)
            if slice_dets:
                extra.extend(slice_dets)
            elif emit_motion_fallback:
                extra.append(
                    Detection(
                        bbox=(float(mx), float(my), float(mx + mw), float(my + mh)),
                        confidence=0.72,
                        class_name="moving_object",
                        class_id=-1,
                        threat_category="motion",
                        color=(0, 215, 255),
                    )
                )

    if emit_motion_fallback:
        combined = detections + extra
        for m in motion_rois:
            if m.w >= w * 0.85 or m.h >= h * 0.85 or m.area < 450:
                continue
            if not _roi_covered_by_detections(m, combined):
                det = Detection(
                    bbox=(float(m.x), float(m.y), float(m.x + m.w), float(m.y + m.h)),
                    confidence=0.68,
                    class_name="moving_object",
                    class_id=-1,
                    threat_category="motion",
                    color=(0, 215, 255),
                )
                extra.append(det)
                combined.append(det)
    return extra


def deduplicate_detections_nms(detections: list[Detection], iou_threshold: float) -> list[Detection]:
    """Class-aware Non-Maximum Suppression across full-frame and sliced detections."""
    if len(detections) <= 1:
        return detections
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    for d in ordered:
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
                if union > 0 and (inter / union) > iou_threshold:
                    suppress = True
                    break
        if not suppress:
            kept.append(d)
    return kept


class YOLOv8PersonDetector(PersonDetector):
    """Ultralytics YOLO person detector (YOLOv8 / YOLO11) with GPU/CPU support."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.35,
        nms_iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "auto",
        logger: Optional[logging.Logger] = None,
        target_classes: Optional[list[str]] = None,
        max_motion_slices: int = 4,
    ) -> None:
        self.target_classes = set(target_classes or ["person"])
        self.max_motion_slices = max_motion_slices
        resolved_path = Path(model_path)
        if not resolved_path.exists():
            alt_models_path = Path("models") / resolved_path.name
            if alt_models_path.exists():
                model_path = str(alt_models_path)
            else:
                raise FileNotFoundError(f"Model not found: {model_path}. Install weights explicitly before startup.")
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.imgsz = imgsz
        self.logger = logger or logging.getLogger(__name__)

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics package not installed. Install it or explicitly select hog/mock.") from exc

        if device == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    # Probe CUDA stability
                    t_probe = torch.zeros((1, 3, 64, 64), device="cuda:0")
                    self.device = "0"
                else:
                    self.device = "cpu"
            except Exception:
                self.device = "cpu"
        else:
            self.device = device

        self.logger.info("Loading YOLO model from %s on device %s...", model_path, self.device)
        self.model = YOLO(model_path, task="detect")
        model_names = getattr(self.model, "names", None)
        if isinstance(model_names, dict) and model_names:
            available_classes = {str(name).lower() for name in model_names.values()}
        else:
            self.model.names = {i: name for i, name in enumerate(COCO_CLASS_NAMES)}
            available_classes = {name.lower() for name in COCO_CLASS_NAMES}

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
        if target_classes_input and not any(c.lower() in ("all", "*", "any") for c in target_classes_input):
            self.yolo_class_ids = [k for k, v in self.model.names.items() if v.lower() in self.target_classes] or None
        else:
            self.yolo_class_ids = None
        # Test 1 sample prediction on selected device; fallback to CPU if driver incompatibility
        if self.device != "cpu":
            try:
                dummy = np.zeros((64, 64, 3), dtype=np.uint8)
                self.model.predict(source=dummy, imgsz=64, device=self.device, verbose=False)
            except Exception as probe_err:
                self.logger.warning("GPU probe failed (%s). Defaulting detector device to CPU.", probe_err)
                self.device = "cpu"
        self.logger.info("YOLO model initialized on device: %s.", self.device)

    def detect(self, frame: np.ndarray, motion_rois: Optional[list[Any]] = None) -> DetectionResult:
        started = time.perf_counter()
        import torch
        yolo_classes = getattr(self, "yolo_class_ids", None)
        try:
            with torch.inference_mode():
                results = self.model.predict(
                    source=frame,
                    imgsz=self.imgsz,
                    conf=self.confidence_threshold,
                    iou=self.nms_iou_threshold,
                    classes=yolo_classes,
                    device=self.device,
                    verbose=False,
                )
        except Exception as pred_err:
            if self.device != "cpu":
                self.logger.warning("Inference failed on %s (%s). Falling back to CPU.", self.device, pred_err)
                self.device = "cpu"
                with torch.inference_mode():
                    results = self.model.predict(
                        source=frame,
                        imgsz=self.imgsz,
                        conf=self.confidence_threshold,
                        iou=self.nms_iou_threshold,
                        classes=yolo_classes,
                        device="cpu",
                        verbose=False,
                    )
            else:
                raise pred_err

        detections: list[Detection] = []
        h, w = frame.shape[:2]

        def _parse_yolo_results(res_obj, offset_x: float = 0.0, offset_y: float = 0.0, scale_factor: float = 1.0) -> list[Detection]:
            parsed = []
            if res_obj and len(res_obj) > 0:
                r = res_obj[0]
                for box in r.boxes:
                    cls_id = int(box.cls[0].item())
                    class_name = r.names.get(cls_id, str(cls_id)).lower()
                    
                    if class_name not in self.target_classes:
                        continue
                    threat_cat, col = classify_threat_label(class_name, cls_id)

                    conf = float(box.conf[0].item())
                    bx1, by1, bx2, by2 = [float(v) for v in box.xyxy[0].tolist()]
                    
                    # Map back to full frame if scaled/offset
                    fx1 = offset_x + (bx1 / scale_factor)
                    fy1 = offset_y + (by1 / scale_factor)
                    fx2 = offset_x + (bx2 / scale_factor)
                    fy2 = offset_y + (by2 / scale_factor)

                    # Clamp to image boundaries
                    fx1 = max(0.0, min(float(w), fx1))
                    fy1 = max(0.0, min(float(h), fy1))
                    fx2 = max(0.0, min(float(w), fx2))
                    fy2 = max(0.0, min(float(h), fy2))

                    if fx2 > fx1 + 4 and fy2 > fy1 + 4:
                        parsed.append(
                            Detection(
                                bbox=(fx1, fy1, fx2, fy2),
                                confidence=conf,
                                class_name=class_name,
                                class_id=cls_id,
                                threat_category=threat_cat,
                                color=col,
                            )
                        )
            return parsed

        # 1. Full-frame inference
        detections.extend(_parse_yolo_results(results))
        del results

        # 2. High-Resolution Motion-Guided Slicing (SAHI-style for small distant targets)
        if motion_rois and self.max_motion_slices > 0:
            def _infer_slice(crop_in: np.ndarray, px1: float, py1: float, scale: float) -> list[Detection]:
                slice_res = self.model.predict(
                    source=crop_in,
                    imgsz=self.imgsz,
                    conf=self.confidence_threshold,
                    iou=self.nms_iou_threshold,
                    classes=yolo_classes,
                    device=self.device,
                    verbose=False,
                )
                return _parse_yolo_results(slice_res, offset_x=px1, offset_y=py1, scale_factor=scale)

            detections.extend(
                apply_motion_guided_slicing(
                    frame=frame,
                    detections=detections,
                    motion_rois=motion_rois,
                    max_motion_slices=self.max_motion_slices,
                    infer_crop_fn=_infer_slice,
                    emit_motion_fallback=getattr(self, "_allow_motion_targets", False),
                )
            )

        # 3. Non-Maximum Suppression (NMS) to eliminate duplicate detections
        detections = deduplicate_detections_nms(detections, self.nms_iou_threshold)

        elapsed = (time.perf_counter() - started) * 1000.0
        return DetectionResult(detections=detections, inference_ms=elapsed, backend_used=f"yolo_{self.device}")

    def get_info(self) -> dict[str, Any]:
        meta = parse_model_metadata(self.model_path, "ultralytics_yolo")
        device_label = str(self.device)
        if str(self.device) != "cpu":
            try:
                import torch
                if torch.cuda.is_available():
                    idx = int(str(self.device).split(":")[-1]) if str(self.device).replace("cuda:", "").isdigit() else 0
                    device_label = torch.cuda.get_device_name(idx)
            except Exception:
                pass
        else:
            from intrusion_system.monitoring.system_info import read_hardware_telemetry
            hw = read_hardware_telemetry()
            model_str = hw.get("device_model") or ""
            device_label = f"{model_str} (CPU)" if model_str else "CPU"
        return {
            "backend": "ultralytics_yolo",
            "backend_label": meta["backend_label"],
            "model_name": meta["model_name"],
            "model_family": meta["model_family"],
            "precision": meta["precision"],
            "model_path": self.model_path,
            "device": device_label,
            "imgsz": self.imgsz,
            "confidence": self.confidence_threshold,
            "nms_iou": self.nms_iou_threshold,
            "target_classes": sorted(self.target_classes),
            "max_motion_slices": self.max_motion_slices,
        }


YOLOPersonDetector = YOLOv8PersonDetector


def create_person_detector(config: dict[str, Any], logger: Optional[logging.Logger] = None) -> PersonDetector:
    """Factory selecting the best available detector according to environment and config."""
    det_cfg = config.get("detection", {})
    backend = det_cfg.get("detector_backend", "auto").lower()
    model_path = det_cfg.get("model_path", "yolov8n.pt")
    conf = float(det_cfg.get("confidence_threshold", 0.35))
    iou = float(det_cfg.get("nms_iou_threshold", 0.45))
    imgsz = int(det_cfg.get("imgsz", 640))
    device = det_cfg.get("device", "auto")
    log = logger or logging.getLogger(__name__)

    if backend == "mock":
        return MockPersonDetector()

    classes = det_cfg.get("target_classes", ["person"])

    # High-Performance Hailo NPU Engine (Raspberry Pi AI HAT+ 2 / Hailo-10H / Hailo-8)
    if backend in ("hailo", "hailo_npu", "hef") or (backend == "auto" and str(model_path).lower().endswith(".hef")):
        try:
            from intrusion_system.detection.hailo_detector import HailoPersonDetector
            return HailoPersonDetector(
                model_path=model_path,
                confidence_threshold=conf,
                nms_iou_threshold=iou,
                imgsz=imgsz,
                target_classes=classes,
                max_motion_slices=det_cfg.get("max_motion_slices", 1),
                logger=log,
            )
        except Exception as hailo_err:
            if backend in ("hailo", "hailo_npu", "hef"):
                raise RuntimeError(f"Hailo NPU detector initialization failed: {hailo_err}") from hailo_err
            log.warning("Hailo NPU engine unavailable (%s); falling back to YOLO.", hailo_err)
            for cand in ("yolo11n_ncnn_model", "yolo11n.onnx", "yolo11n.pt", "yolov8n.pt"):
                if os.path.exists(cand):
                    model_path = cand
                    break

    # High-Performance TensorRT FP16 Engine on NVIDIA GPU
    if backend in ("tensorrt", "trt", "engine") or (backend == "auto" and str(model_path).endswith(".engine")):
        try:
            from intrusion_system.detection.tensorrt_detector import TensorRTPersonDetector
            return TensorRTPersonDetector(
                engine_path=model_path,
                imgsz=imgsz,
                confidence_threshold=conf,
                nms_iou_threshold=iou,
                target_classes=classes,
                max_motion_slices=det_cfg.get("max_motion_slices", 1),
                logger=log,
            )
        except Exception as trt_err:
            if backend in ("tensorrt", "trt", "engine"):
                raise RuntimeError(f"TensorRT detector initialization failed: {trt_err}") from trt_err
            log.warning("TensorRT engine unavailable (%s); falling back to PyTorch YOLO.", trt_err)

    if backend in ("auto", "pytorch", "yolo"):
        try:
            pt_path = model_path
            if str(pt_path).endswith(".engine"):
                candidate_pt = str(pt_path).replace(".engine", ".pt")
                prefer_v8 = "yolov8" in str(pt_path).lower()
                fallback_candidates = (
                    (candidate_pt, "yolov8n_ncnn_model", "yolov8n.pt", "yolo11n_ncnn_model", "yolo11n.pt")
                    if prefer_v8
                    else (candidate_pt, "yolo11n_ncnn_model", "yolo11n.onnx", "yolo11n.pt", "yolov8n.pt")
                )
                for cand in fallback_candidates:
                    if os.path.exists(cand):
                        pt_path = cand
                        break
            return YOLOv8PersonDetector(
                model_path=pt_path, confidence_threshold=conf,
                nms_iou_threshold=iou, imgsz=imgsz, device=device, logger=log,
                target_classes=classes, max_motion_slices=det_cfg.get("max_motion_slices", 4),
            )
        except Exception as exc:
            if backend != "auto" or not det_cfg.get("allow_hog_fallback", False):
                raise RuntimeError(f"YOLO initialization failed: {exc}. Install requirements or explicitly select hog/mock.") from exc
            if set(classes) != {"person"}:
                raise ValueError("HOG fallback supports only target_classes: [person]") from exc
            log.warning("Explicitly enabled fallback: YOLO unavailable (%s); using OpenCV HOG", exc)
            return OpenCVColorDetector(confidence_threshold=conf, imgsz=imgsz)
    if backend in ("opencv_hog", "hog"):
        if set(classes) != {"person"}:
            raise ValueError("HOG supports only target_classes: [person]")
        return OpenCVColorDetector(confidence_threshold=conf, imgsz=imgsz)
    raise ValueError(f"Unsupported detector_backend '{backend}'. Use auto, hailo, tensorrt, pytorch, yolo, hog or mock.")
