"""Replay through the live application, using media time and isolated output."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any
import uuid
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
from intrusion_system.main import IntrusionDetectionApp
from intrusion_system.events.storage import atomic_json


def replay_video(video_path: str | Path, config_path: str | Path = "config/config.yaml",
                 save_annotated: bool = False, output_annotated_path: str | Path | None = None,
                 output_root: str | Path | None = None, max_frames: int | None = None,
                 config_overrides: dict[str, Any] | None = None, start_frame: int = 0,
                 annotate_hud: bool = False) -> dict[str, Any]:
    video = Path(video_path).resolve()
    if not video.is_file():
        raise FileNotFoundError(video)
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    if not isinstance(start_frame, int) or start_frame < 0:
        raise ValueError("start_frame must be a nonnegative integer")
    decoder_threads = (config_overrides or {}).get("camera", {}).get("decoder_threads", 0)
    if decoder_threads and hasattr(cv2, "CAP_PROP_N_THREADS"):
        probe = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, decoder_threads])
    else:
        probe = cv2.VideoCapture(str(video))
    try:
        if not probe.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")
        fps = probe.get(cv2.CAP_PROP_FPS)
        width, height = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH)), int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0 and start_frame >= frame_count:
            raise ValueError("start_frame is beyond the end of the video")
        if not (0 < fps < 1000) or width < 1 or height < 1:
            raise ValueError("Video does not supply valid dimensions and FPS")
    finally:
        probe.release()
    run_dir = Path(output_root or "data/evaluations").resolve() / (video.stem + "_" + uuid.uuid4().hex[:12])
    run_dir.mkdir(parents=True)
    overrides = {k: dict(v) if isinstance(v, dict) else v for k, v in (config_overrides or {}).items()}
    safe = {
        "camera": {"type": "file", "model": "recorded_video", "source": str(video), "loop": False, "real_time": False,
                   "fps": fps, "width": width, "height": height, "start_frame": start_frame},
        "camera_control": {"enabled": False},
        "system": {"display": False, "device_id": "replay_node", "log_file": str(run_dir / "replay.log")},
        "events": {"storage_root": str(run_dir), "database_path": str(run_dir / "events.db"),
                   "evidence_dir": str(run_dir / "events"), "detected_intruder_dir": str(run_dir / "gallery")},
        "monitoring": {"metrics_export_path": str(run_dir / "metrics.json")},
    }
    for section, values in safe.items():
        target = overrides.setdefault(section, {})
        for k, v in values.items():
            target.setdefault(k, v)
    init_start = time.perf_counter()
    app = IntrusionDetectionApp(config_path, overrides)
    initialization_seconds = time.perf_counter() - init_start
    annotated = None
    temporary_video = None
    total_detections = total_frames = 0
    predictions = []
    try:
        if save_annotated:
            destination = Path(output_annotated_path or run_dir / "annotated.mp4").resolve()
            if destination == video:
                raise ValueError("Annotated output must not overwrite the input video")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_video = destination.with_name(f".{destination.stem}_{uuid.uuid4().hex[:8]}.partial.mp4")
            annotated = cv2.VideoWriter(str(temporary_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not annotated.isOpened():
                raise OSError("Annotated video encoder could not open")
        def on_event(event_id, packet, candidate, zone):
            predictions.append({"event_id": event_id, "time_seconds": (packet.frame_id - 1) / fps,
                                "track_id": candidate.track_id, "class_name": candidate.class_name,
                                "zone_name": zone.zone_name})
        def on_frame(packet, tracks, detections, candidates):
            nonlocal total_frames, total_detections
            total_frames += 1
            total_detections += len(detections)
            if total_frames % 50 == 0 or (max_frames and total_frames >= max_frames):
                total_target = max_frames or (frame_count if frame_count > 0 else 0)
                pct = f"{round(total_frames / total_target * 100, 1)}%" if total_target else ""
                print(f"[REPLAY PROGRESS] Frame {total_frames}/{total_target} ({pct}) | Detections: {total_detections} | Confirmed Events: {len(predictions)}", flush=True)
            if annotated is not None:
                if annotate_hud:
                    snapshot = app.metrics.compute_snapshot()
                    is_alert = any(getattr(c, "evidence_captured", False) or "CONFIRMED" in str(getattr(c, "state", "")) for c in candidates)
                    mot_score = getattr(app, "_last_motion_score", 0.0)
                    vis = app.hud_renderer.render(packet.image, tracks, detections, app.zone_manager.zones,
                                                   motion_score=mot_score, fps=snapshot.fps_processing,
                                                   latency_ms=snapshot.avg_pipeline_ms,
                                                   is_threat_alert=is_alert)
                else:
                    vis = packet.image.copy()
                    for detection in detections:
                        x1, y1, x2, y2 = map(int, detection.bbox)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                annotated.write(vis)
            if max_frames is not None and total_frames >= max_frames:
                app.stop()
        app.frame_observer = on_frame
        app.event_observer = on_event
        started = time.perf_counter()
        app.start()
        elapsed = time.perf_counter() - started
    finally:
        app.stop()
        if annotated is not None:
            annotated.release()
    expected = min(max_frames, frame_count - start_frame) if max_frames and frame_count > 0 else frame_count - start_frame
    if expected > 0 and abs(total_frames - expected) > 5:
        raise OSError(f"Replay processed {total_frames} of {expected} expected frames")
    if temporary_video is not None and temporary_video.exists():
        encoded = cv2.VideoCapture(str(temporary_video))
        enc_frames = 0
        try:
            if encoded.isOpened():
                enc_frames = int(encoded.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            encoded.release()
        temporary_video.replace(destination)
        if total_frames > 0 and enc_frames > 0 and abs(enc_frames - total_frames) > 10:
            raise OSError("Annotated output frame count does not match processed frames")
    results = {
        "video": str(video), "output_directory": str(run_dir),
        "total_frames": total_frames, "total_detections": total_detections,
        "confirmed_events": len(predictions), "predictions": predictions,
        "source_fps": fps, "evaluated_media_seconds": total_frames / fps,
        "start_frame": start_frame,
        "expected_frames": expected if expected > 0 else None,
        "initialization_seconds": round(initialization_seconds, 3),
        "elapsed_seconds": round(elapsed, 3), "avg_fps": round(total_frames / max(elapsed, 1e-9), 2),
        "timing_scope": "Processing, evidence output and shutdown; model initialization reported separately; first inference included",
        "backend": app.person_detector.get_info(), "metrics": asdict(app.metrics.compute_snapshot()),
    }
    atomic_json(run_dir / "results.json", results)
    atomic_json(run_dir / "effective_config.json", app.config)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--save-annotated", action="store_true")
    parser.add_argument("--out", help="Annotated video destination")
    parser.add_argument("--output-root", default="data/evaluations")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--backend", choices=["yolo", "pytorch", "auto", "hailo", "hog", "mock", "tensorrt", "trt"])
    parser.add_argument("--model", help="Path to weights or TensorRT engine")
    args = parser.parse_args()
    overrides = {}
    if args.backend:
        if args.backend == "hailo":
            overrides.setdefault("detection", {})["detector_backend"] = "hailo"
            if not args.model:
                overrides["detection"]["model_path"] = "models/yolov11m_h10.hef"
        elif args.backend in ("tensorrt", "trt"):
            overrides.setdefault("detection", {})["detector_backend"] = "auto"
            if not args.model:
                overrides["detection"]["model_path"] = "yolo11n_fp16.engine"
        else:
            overrides.setdefault("detection", {})["detector_backend"] = args.backend
    if args.model:
        overrides.setdefault("detection", {})["model_path"] = args.model
    overrides = overrides if overrides else None
    result = replay_video(args.video, args.config, args.save_annotated, args.out,
                          args.output_root, args.max_frames, overrides, args.start_frame)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
