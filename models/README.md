# Vision Models Directory & Deployment Guide

This directory holds or documents deep-learning weights and accelerated inference formats for real-time person detection.

## 1. Included & Supported Formats

| Model / Path | Framework | Target Hardware | Notes |
| :--- | :--- | :--- | :--- |
| `yolo11n.pt` | PyTorch / Ultralytics | Universal CPU / GPU | Included at repository root |
| `yolov8n.pt` | PyTorch / Ultralytics | Universal CPU / GPU | Included at repository root |
| `yolo11n_ncnn_model/` | NCNN (ARM NEON) | **Raspberry Pi 5** (Recommended) | Generated via `./run --export-ncnn` |
| `yolo11n.onnx` | ONNX Runtime | Raspberry Pi 5 / x86 CPU | Generated via `scripts/export_pi5_model.py --format onnx` |
| `*.engine` | TensorRT FP16 | NVIDIA Jetson (Nano/TX2/Xavier) | Hardware-specific; compile on Jetson only |

## 2. Exporting NCNN for Raspberry Pi 5

Run on the Raspberry Pi 5 after `./scripts/install_dependencies.sh`:

```bash
./run --export-ncnn --model yolo11n.pt --imgsz 416
```

This creates `yolo11n_ncnn_model/` in the project root, which `scripts/run_siyi_live.py` and `config/config_pi5.yaml` auto-detect automatically.
