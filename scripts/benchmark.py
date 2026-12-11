"""Measure offline throughput of the live pipeline on a supplied video."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.replay_video import replay_video
from intrusion_system.events.storage import atomic_json


def run_benchmark(config_path="config/config.yaml", num_frames=300, video_path="video.mp4",
                  output_root="data/benchmarks"):
    report = replay_video(video_path, config_path, max_frames=num_frames, output_root=output_root)
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "processor": platform.processor()}
    for package in ("numpy", "opencv-python", "torch", "ultralytics"):
        try:
            environment[package] = version(package)
        except Exception:
            environment[package] = "not installed under this distribution name"
    if report["backend"].get("backend") == "ultralytics_yolo":
        import torch
        environment["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            environment["gpu"] = torch.cuda.get_device_name(0)
    report["environment"] = environment
    report["interpretation"] = "Single offline run; includes inference and evidence work actually triggered by this footage. No accuracy or target-hardware guarantee. Metrics latencies are rolling last-50 measurements."
    atomic_json(Path(report["output_directory"]) / "benchmark.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--video", default="video.mp4")
    parser.add_argument("--output-root", default="data/benchmarks")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.config, args.frames, args.video, args.output_root), indent=2))
