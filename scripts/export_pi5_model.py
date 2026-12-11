#!/usr/bin/env python3
"""Export YOLO PyTorch weights to accelerated Raspberry Pi 5 format (NCNN or ONNX)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n.pt", help="Input .pt weights (default: yolo11n.pt)")
    parser.add_argument("--format", choices=["ncnn", "onnx"], default="ncnn", help="Export format (default: ncnn)")
    parser.add_argument("--imgsz", type=int, default=416, help="Export input resolution (default: 416)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        print(f"[!] Model file not found: {model_path}", file=sys.stderr)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        print(f"[!] Ultralytics is required to export models: {exc}", file=sys.stderr)
        return 1

    print(f"[*] Exporting {model_path} -> {args.format.upper()} (imgsz={args.imgsz})...")
    model = YOLO(str(model_path), task="detect")
    exported = model.export(format=args.format, imgsz=args.imgsz)
    print(f"[+] Exported successfully: {exported}")

    try:
        import numpy as np
        verify_model = YOLO(str(exported), task="detect")
        dummy = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
        verify_model.predict(source=dummy, imgsz=args.imgsz, device="cpu", verbose=False)
        print(f"[+] Verification inference passed for {exported}")
    except Exception as exc:
        print(f"[!] Export succeeded, but verification inference raised: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
