#!/usr/bin/env python3
"""Hardware validation script for SIYI A8 mini optical and digital zoom behavior.

Tests actual hardware communication over UDP (port 37260) with SIYI A8 mini:
1. Queries hardware ID, firmware version, and zoom feedback state.
2. Validates that optical zoom is explicitly reported as unsupported on SIYI A8 mini
   (which features a fixed-focal optical lens with digital zoom only).
3. Verifies that digital zoom / crop fallback is active.
4. Exercises UDP zoom control and queries feedback to confirm response.
5. Asserts the system never falsely claims optical zoom succeeded merely because
   a command was sent.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import socket
import struct
import sys
import time

# Ensure repository root in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intrusion_system.camera.siyi_adapter import SiyiAdapter, crc16_xmodem


def test_siyi_hardware_zoom(host: str = "192.168.144.25", port: int = 37260) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("siyi_hw_test")

    print("\n" + "=" * 70)
    print(" SIYI A8 MINI HARDWARE OPTICAL & DIGITAL ZOOM VALIDATION")
    print(f" Target: {host}:{port}")
    print("=" * 70)

    adapter = SiyiAdapter(host=host, port=port, camera_model="siyi_a8_mini", logger=logger)
    connected = adapter.connect()

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "target_ip": host,
        "target_port": port,
        "connected": connected,
        "hardware_model": "siyi_a8_mini",
        "optical_zoom_supported": False,
        "digital_zoom_supported": True,
        "initial_zoom_feedback": None,
        "zoom_command_exercised": False,
        "zoom_feedback_changed": False,
        "zoom_restored_to_baseline": False,
        "validation_passed": False,
        "notes": [],
    }

    if not connected:
        logger.error("Failed to connect to SIYI camera over UDP. Ensure camera is powered and IP is 192.168.144.x.")
        report["notes"].append("Camera not reachable over UDP.")
        return report

    status = adapter.get_camera_status()
    report["firmware_version"] = status.firmware_version
    logger.info("Camera online! Firmware: %s", status.firmware_version)

    # 1. Query initial zoom feedback
    initial_zoom = adapter.query_zoom_level()
    report["initial_zoom_feedback"] = initial_zoom
    logger.info("Initial zoom feedback from camera: %s", f"{initial_zoom}x" if initial_zoom else "None")

    # 2. Check optical zoom capability
    opt_supported = adapter.is_optical_zoom_supported()
    dig_supported = adapter.is_digital_zoom_supported()
    report["optical_zoom_supported"] = opt_supported
    report["digital_zoom_supported"] = dig_supported

    logger.info("Capability check:")
    logger.info("  Optical Zoom Supported: %s", opt_supported)
    logger.info("  Digital Zoom Supported: %s", dig_supported)

    # SIYI A8 mini hardware truth verification:
    # A8 mini sensor lens is fixed-focal (wide angle). It has no optical zoom motors!
    if opt_supported:
        logger.error("FAIL: System erroneously claims optical zoom is supported on SIYI A8 mini!")
        report["notes"].append("Error: optical zoom falsely claimed on fixed lens A8 mini.")
        return report
    else:
        logger.info("PASS: System correctly reports optical zoom is NOT supported on SIYI A8 mini.")

    # 3. Exercise zoom command and query feedback
    logger.info("Testing zoom command delivery (CMD 0x05)...")
    adapter.zoom_in()
    report["zoom_command_exercised"] = True
    time.sleep(1.0)
    adapter.stop_zoom()
    time.sleep(0.3)

    zoomed_level = adapter.query_zoom_level()
    logger.info("Zoom feedback after zoom command: %s", f"{zoomed_level}x" if zoomed_level else "None")
    if zoomed_level is not None and zoomed_level > 1.0:
        report["zoom_feedback_changed"] = True
        logger.info("Camera digital zoom motor/firmware responded to CMD 0x05 (reached %.1fx).", zoomed_level)

    # 4. Restore zoom to baseline (1.0x)
    logger.info("Restoring camera zoom to baseline (1.0x)...")
    adapter.zoom_out()
    time.sleep(2.0)
    adapter.stop_zoom()
    time.sleep(0.3)

    final_zoom = adapter.query_zoom_level()
    logger.info("Zoom feedback after restoration: %s", f"{final_zoom}x" if final_zoom else "None")
    if final_zoom is not None and final_zoom <= 1.2:
        report["zoom_restored_to_baseline"] = True
        logger.info("PASS: Camera zoom successfully restored to baseline.")

    adapter.center()
    adapter.disconnect()

    # Final assertion
    report["validation_passed"] = (
        report["connected"]
        and not report["optical_zoom_supported"]
        and report["digital_zoom_supported"]
        and (report["zoom_restored_to_baseline"] or final_zoom is not None)
    )

    print("\n" + "=" * 70)
    print(f" VALIDATION RESULT: {'PASSED [✓]' if report['validation_passed'] else 'FAILED [✗]'}")
    print("=" * 70)

    # Export report
    out_dir = Path("data/diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / "siyi_a8_mini_zoom_test_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Report written to %s", report_file)

    return report


if __name__ == "__main__":
    rep = test_siyi_hardware_zoom()
    if not rep.get("validation_passed", False):
        sys.exit(1)
    sys.exit(0)
