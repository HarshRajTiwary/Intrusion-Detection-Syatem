#!/usr/bin/env python3
"""Run live camera feed from SIYI Ethernet camera with real-time HUD and intruder capture."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# Add repo root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intrusion_system.main import IntrusionDetectionApp, display_available


def check_ethernet_link(interface: str = "eth0") -> bool:
    carrier_path = Path(f"/sys/class/net/{interface}/carrier")
    if not carrier_path.exists():
        return False
    try:
        return carrier_path.read_text(encoding="ascii").strip() == "1"
    except OSError:
        return False


def ping_camera(host: str = "192.168.144.25") -> bool:
    try:
        ret = subprocess.run(["ping", "-c", "1", "-W", "1", host],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return ret.returncode == 0
    except Exception:
        return False


def run_live(config_path: str = "config/config.yaml",
             camera_source: str = "rtsp://192.168.144.25:8554/main.264",
             imgsz: int = 320,
             gui: bool = True,
             wait_for_link: bool = True):
    print("=" * 70)
    print(" JETSON NANO + SIYI ETHERNET CAMERA LIVE SURVEILLANCE PIPELINE")
    print("=" * 70)
    print(f"Target RTSP Feed : {camera_source}")
    print(f"Inference Res    : {imgsz}x{imgsz} (Optimized for High FPS)")
    print(f"Target Classes   : ['person'] (Fast Class-Aware NMS)")
    print(f"Motion Gating    : Enabled (Dynamic Deep Inference Bypass)")
    print(f"Evidence Storage : detected_intruder/")
    print(f"Web Dashboard    : http://localhost:8080/")
    print("=" * 70)

    if not check_ethernet_link("eth0"):
        print("\n[!] Ethernet interface 'eth0' link is DOWN (Link detected: no).")
        print("    Please connect the RJ45 cable from the SIYI camera to the Jetson Nano")
        print("    and ensure the camera / air unit is powered ON (12V-24V).")
        if wait_for_link:
            print("\nWaiting for camera Ethernet link to come online (Ctrl+C to abort)...", flush=True)
            while not check_ethernet_link("eth0"):
                time.sleep(1.0)
            print("[+] Ethernet physical carrier DETECTED on eth0!", flush=True)

    print("[*] Verifying IP connectivity to camera at 192.168.144.25...", flush=True)
    attempts = 0
    while not ping_camera("192.168.144.25"):
        attempts += 1
        if attempts > 10:
            print("[!] Warning: Camera at 192.168.144.25 did not respond to ICMP ping, attempting RTSP connection anyway...")
            break
        print(f"    Waiting for camera network stack ({attempts}/10)...", flush=True)
        time.sleep(1.0)

    if attempts <= 10:
        print("[+] Camera IP 192.168.144.25 is REACHABLE!", flush=True)

    overrides = {
        "camera": {
            "type": "siyi",
            "model": "siyi_a8_mini",
            "source": camera_source,
            "control_host": "192.168.144.25",
            "control_port": 37260,
            "width": 1280,
            "height": 720,
            "fps": 25,
        },
        "camera_control": {
            "enabled": True,
            "coarse_to_fine": True,
        },
        "detection": {
            "target_classes": ["person"],
            "imgsz": imgsz,
            "max_motion_slices": 1,
            "enable_motion_gating": True,
            "confidence_threshold": 0.35,
        },
        "system": {
            "display": gui and display_available(),
        },
        "events": {
            "detected_intruder_dir": "detected_intruder",
        },
        "monitoring": {
            "watchdog_timeout_seconds": 30.0,
        }
    }

    print("\n[*] Initializing Live Intrusion Detection Application...", flush=True)
    app = IntrusionDetectionApp(config_path=config_path, config_overrides=overrides)
    if gui and display_available():
        app.enable_display = True
        print("[+] Live Cyber-Tactical HUD GUI will display on your screen (DISPLAY=:0).")
        print("    - Press 'q' or ESC in the window to quit.")
        print("    - Press 's' to capture an instant snapshot.")
        print("    - Press 'z' to toggle HUD telemetry overlay.\n")
    else:
        app.enable_display = False
        print("[*] Running in headless mode (live telemetry and snapshots streamed to dashboard).\n")

    try:
        app.start()
    except KeyboardInterrupt:
        print("\n[!] User interrupted live feed. Shutting down gracefully...")
    finally:
        app.stop()
        print("[+] Live surveillance session closed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--source", default="rtsp://192.168.144.25:8554/main.264")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--no-gui", action="store_true", help="Disable on-screen OpenCV GUI window")
    parser.add_argument("--no-wait", action="store_true", help="Do not wait for carrier link")
    args = parser.parse_args()

    os.environ["OPENBLAS_CORETYPE"] = "ARMV8"
    run_live(config_path=args.config, camera_source=args.source,
             imgsz=args.imgsz, gui=not args.no_gui, wait_for_link=not args.no_wait)
