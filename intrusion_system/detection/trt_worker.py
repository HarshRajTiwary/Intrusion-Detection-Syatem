#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TensorRT Inference Worker running on Jetson GPU.

Compatible with Python 3.6+ and native NVIDIA JetPack 4.6 bindings.
Communicates with the host surveillance pipeline via Unix Domain Socket.
"""
import os
import sys
import time
import json
import struct
import socket
import select
import traceback
import numpy as np
import cv2

os.environ["OPENBLAS_CORETYPE"] = "ARMV8"

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    trt = None
    cuda = None

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

def nms_boxes(boxes, scores, iou_thresh=0.45):
    if len(boxes) == 0:
        return []
    boxes = np.array(boxes, dtype=np.float32)
    scores = np.array(scores, dtype=np.float32)
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 0] + boxes[:, 2]
    y2 = boxes[:, 1] + boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / np.maximum(1e-6, (areas[i] + areas[order[1:]] - inter))
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep

class TRTEngineWrapper(object):
    def __init__(self, engine_path, imgsz=320, conf_thresh=0.35, nms_thresh=0.45, target_classes=None):
        self.engine_path = engine_path
        self.imgsz = imgsz
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.target_classes = set(target_classes or ["person"])
        
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        self.input_shape = self.engine.get_binding_shape(0)
        self.output_shape = self.engine.get_binding_shape(1)
        if len(self.input_shape) >= 2 and self.input_shape[-1] > 0:
            self.imgsz = int(self.input_shape[-1])
        
        # Pinned host memory & CUDA device memory
        self.h_input = cuda.pagelocked_empty(trt.volume(self.input_shape), dtype=np.float32)
        self.h_output = cuda.pagelocked_empty(trt.volume(self.output_shape), dtype=np.float32)
        self.d_input = cuda.mem_alloc(self.h_input.nbytes)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)
        self.stream = cuda.Stream()
        
        # Warmup GPU
        np.copyto(self.h_input, np.zeros(self.input_shape, dtype=np.float32).ravel())
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)
        self.context.execute_async_v2(bindings=[int(self.d_input), int(self.d_output)], stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()

    def infer(self, frame_bgr, orig_w=None, orig_h=None):
        h, w = frame_bgr.shape[:2]
        target_w = orig_w or w
        target_h = orig_h or h
        
        # Preprocess: resize to imgsz, convert BGR->RGB, normalize 0..1, CHW
        if (w, h) != (self.imgsz, self.imgsz):
            resized = cv2.resize(frame_bgr, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        else:
            resized = frame_bgr
            
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) * (1.0 / 255.0)
        blob = np.transpose(blob, (2, 0, 1))
        blob = np.ascontiguousarray(blob)
        
        np.copyto(self.h_input, blob.ravel())
        
        t0 = time.perf_counter()
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)
        self.context.execute_async_v2(bindings=[int(self.d_input), int(self.d_output)], stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0
        
        # Postprocess: (1, 84, 2100) -> (2100, 84)
        out = np.array(self.h_output).reshape(84, -1).T
        boxes_raw = out[:, :4]
        scores_raw = out[:, 4:]
        
        scale_x = float(target_w) / float(self.imgsz)
        scale_y = float(target_h) / float(self.imgsz)

        # Fast-path for single target class (person = class 0)
        if self.target_classes == {"person"}:
            confidences = scores_raw[:, 0]
            mask = confidences >= self.conf_thresh
            filtered_boxes = boxes_raw[mask]
            filtered_confs = confidences[mask]
            
            xywh_boxes = []
            parsed_dets = []
            for i in range(len(filtered_boxes)):
                cx, cy, bw, bh = filtered_boxes[i]
                x = (cx - bw / 2.0) * scale_x
                y = (cy - bh / 2.0) * scale_y
                bw_scaled = bw * scale_x
                bh_scaled = bh * scale_y
                xywh_boxes.append([x, y, bw_scaled, bh_scaled])
                parsed_dets.append({
                    "class_id": 0,
                    "class_name": "person",
                    "confidence": float(filtered_confs[i]),
                })
        else:
            class_ids = np.argmax(scores_raw, axis=1)
            confidences = scores_raw[np.arange(len(scores_raw)), class_ids]
            mask = confidences >= self.conf_thresh
            filtered_boxes = boxes_raw[mask]
            filtered_confs = confidences[mask]
            filtered_classes = class_ids[mask]
            
            xywh_boxes = []
            parsed_dets = []
            for i in range(len(filtered_boxes)):
                cls_id = int(filtered_classes[i])
                cls_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id)
                if self.target_classes and cls_name not in self.target_classes:
                    continue
                
                cx, cy, bw, bh = filtered_boxes[i]
                x = (cx - bw / 2.0) * scale_x
                y = (cy - bh / 2.0) * scale_y
                bw_scaled = bw * scale_x
                bh_scaled = bh * scale_y
                
                xywh_boxes.append([x, y, bw_scaled, bh_scaled])
                parsed_dets.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": float(filtered_confs[i]),
                })
            
        kept_indices = nms_boxes(xywh_boxes, [d["confidence"] for d in parsed_dets], self.nms_thresh)
        final_detections = []
        for idx in kept_indices:
            bx, by, bw, bh = xywh_boxes[idx]
            x1 = max(0.0, float(bx))
            y1 = max(0.0, float(by))
            x2 = min(float(target_w), float(bx + bw))
            y2 = min(float(target_h), float(by + bh))
            if x2 > x1 + 2 and y2 > y1 + 2:
                final_detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": parsed_dets[idx]["confidence"],
                    "class_name": parsed_dets[idx]["class_name"],
                    "class_id": parsed_dets[idx]["class_id"],
                })
                
        return final_detections, infer_ms

def recv_exact(conn, num_bytes):
    buf = bytearray(num_bytes)
    view = memoryview(buf)
    rec = 0
    while rec < num_bytes:
        chunk = conn.recv_into(view[rec:])
        if not chunk:
            return None
        rec += chunk
    return buf

def run_server(sock_path, engine_path, imgsz=320, conf_thresh=0.35, nms_thresh=0.45, target_classes=None):
    if os.path.exists(sock_path):
        os.unlink(sock_path)
        
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(sock_path)
    server.listen(1)
    
    print("[TRT_WORKER] Initializing TensorRT Engine: %s..." % engine_path)
    wrapper = TRTEngineWrapper(engine_path, imgsz=imgsz, conf_thresh=conf_thresh,
                               nms_thresh=nms_thresh, target_classes=target_classes)
    print("[TRT_WORKER] Engine online! Listening on %s" % sock_path)
    sys.stdout.flush()
    
    while True:
        try:
            conn, _ = server.accept()
        except KeyboardInterrupt:
            break
            
        try:
            while True:
                # Read 4-byte header length
                header_raw = recv_exact(conn, 4)
                if not header_raw:
                    break
                header_len = struct.unpack("!I", header_raw)[0]
                meta_json = recv_exact(conn, header_len)
                if not meta_json:
                    break
                meta = json.loads(meta_json.decode("utf-8"))
                cmd = meta.get("cmd")
                
                if cmd == "detect":
                    w = meta["width"]
                    h = meta["height"]
                    orig_w = meta.get("orig_w", w)
                    orig_h = meta.get("orig_h", h)
                    frame_bytes = recv_exact(conn, w * h * 3)
                    if not frame_bytes:
                        break
                    frame = np.frombuffer(frame_bytes, dtype=np.uint8).reshape((h, w, 3))
                    
                    detections, infer_ms = wrapper.infer(frame, orig_w=orig_w, orig_h=orig_h)
                    resp = json.dumps({"status": "ok", "detections": detections, "infer_ms": infer_ms}).encode("utf-8")
                    conn.sendall(struct.pack("!I", len(resp)) + resp)
                elif cmd == "ping":
                    resp = json.dumps({
                        "status": "pong",
                        "engine": engine_path,
                        "imgsz": wrapper.imgsz,
                        "requested_imgsz": imgsz,
                        "input_shape": [int(x) for x in wrapper.input_shape],
                        "output_shape": [int(x) for x in wrapper.output_shape],
                    }).encode("utf-8")
                    conn.sendall(struct.pack("!I", len(resp)) + resp)
                elif cmd == "stop":
                    resp = json.dumps({"status": "stopping"}).encode("utf-8")
                    conn.sendall(struct.pack("!I", len(resp)) + resp)
                    return
        except Exception as e:
            traceback.print_exc()
        finally:
            conn.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", default="/tmp/intrusion_trt.sock")
    parser.add_argument("--engine", default="yolo11n_416_fp16.engine")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--nms", type=float, default=0.45)
    parser.add_argument("--classes", nargs="*", default=["person"])
    args = parser.parse_args()
    
    run_server(args.socket, args.engine, imgsz=args.imgsz, conf_thresh=args.conf,
               nms_thresh=args.nms, target_classes=args.classes)
