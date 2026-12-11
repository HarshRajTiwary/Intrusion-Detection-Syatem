"""Export an annotated video through the same pipeline used for live detection."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.replay_video import replay_video


def process_video(input_video_path, output_video_path, config_path="config/config.yaml",
                  start_frame=0, max_frames=None, detected_intruder_dir="detected_intruder",
                  config_overrides=None):
    overrides = {k: dict(v) if isinstance(v, dict) else v for k, v in (config_overrides or {}).items()}
    intruder_dir = Path(detected_intruder_dir).resolve()
    intruder_dir.mkdir(parents=True, exist_ok=True)
    overrides.setdefault("events", {})["detected_intruder_dir"] = str(intruder_dir)

    result = replay_video(input_video_path, config_path, save_annotated=True,
                          output_annotated_path=output_video_path, max_frames=max_frames,
                          start_frame=start_frame, annotate_hud=True, config_overrides=overrides)
    
    # Ensure any gallery outputs in output_directory are also in detected_intruder_dir
    run_gallery = Path(result["output_directory"]) / "gallery"
    if run_gallery.is_dir() and run_gallery != intruder_dir:
        import shutil
        for item in run_gallery.iterdir():
            dest = intruder_dir / item.name
            if not dest.exists():
                shutil.copy2(item, dest)

    return dict(result, input_video=result["video"], output_video=str(Path(output_video_path).resolve()),
                confirmed_intrusions=result["confirmed_events"], processing_time_sec=result["elapsed_seconds"],
                detected_intruder_directory=str(intruder_dir))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="data/exports/annotated.mp4")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--detected-intruder-dir", default="detected_intruder")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--enable-motion-gating", action="store_true", default=False)
    parser.add_argument("--no-event-clips", action="store_true", default=False, help="Disable intermediate before/after video clips to conserve storage")
    parser.add_argument("--disable-camera-motion-compensation", action="store_true", default=False, help="Disable camera pan/tilt compensation to optimize replay FPS")
    parser.add_argument("--model", default=next((p for p in ("yolo11n_ncnn_model", "yolo11n_fp16.engine", "yolo11n.pt", "yolov8n.pt") if Path(p).exists()), None), help="Path to weights, NCNN dir, or TensorRT engine")
    parser.add_argument("--backend", default=None, choices=["auto", "hailo", "tensorrt", "trt", "yolo", "pytorch", "hog", "mock"])
    args = parser.parse_args()

    custom_overrides = {}
    if args.imgsz:
        custom_overrides.setdefault("detection", {})["imgsz"] = args.imgsz
    if args.enable_motion_gating:
        custom_overrides.setdefault("detection", {})["enable_motion_gating"] = True
    if args.no_event_clips:
        custom_overrides.setdefault("events", {})["record_video_clips"] = False
    if args.disable_camera_motion_compensation:
        custom_overrides.setdefault("motion", {})["camera_motion_compensation"] = False
    if args.backend:
        custom_overrides.setdefault("detection", {})["detector_backend"] = args.backend
    if args.model:
        custom_overrides.setdefault("detection", {})["model_path"] = args.model

    print(json.dumps(process_video(args.video, args.out, args.config, args.start_frame, args.max_frames,
                                   args.detected_intruder_dir, custom_overrides), indent=2))
