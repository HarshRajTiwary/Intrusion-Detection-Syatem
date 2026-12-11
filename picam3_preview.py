#!/usr/bin/env python3
"""
Pi Camera Module 3 Live Preview & Color Calibration Server
Compatible with:
- Raspberry Pi 5 / Pi 4 (Picamera2 / rpicam-vid MJPEG / GStreamer libcamerasrc)
- NVIDIA Jetson Nano (GStreamer nvarguscamerasrc)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

IS_JETSON = Path("/etc/nv_tegra_release").is_file()

config = {
    "sensor_id": 0,
    "wbmode": 1,           # 1=auto, 2=tungsten, 3=fluorescent, 4=indoor, 5=daylight
    "flip_method": 2 if IS_JETSON else 0,  # 2=rotate-180, 0=none
    "contrast": 1.35 if IS_JETSON else 1.0,
    "brightness": -0.08 if IS_JETSON else 0.0,
    "saturation": 1.45 if IS_JETSON else 1.0,
    "isp_saturation": 1.3,
}

current_frame_bytes = None
frame_lock = threading.Lock()
pipeline_lock = threading.Lock()
running = True
proc_capture = None
picam2_obj = None
active_backend = "initializing"


def _awb_name(wbmode: int) -> str:
    return {
        1: "auto",
        2: "tungsten",
        3: "fluorescent",
        4: "indoor",
        5: "daylight",
    }.get(int(wbmode), "auto")


def _stop_capture_handles():
    global proc_capture, picam2_obj
    if picam2_obj is not None:
        for fn in ("stop", "close"):
            m = getattr(picam2_obj, fn, None)
            if callable(m):
                try:
                    m()
                except Exception:
                    pass
        picam2_obj = None

    if proc_capture is not None and proc_capture.poll() is None:
        proc_capture.terminate()
        try:
            proc_capture.wait(timeout=2.0)
        except Exception:
            proc_capture.kill()
    proc_capture = None


def start_capture_process():
    global proc_capture, picam2_obj, active_backend
    with pipeline_lock:
        _stop_capture_handles()

        if IS_JETSON:
            cmd = [
                "gst-launch-1.0", "-q",
                "nvarguscamerasrc", f"sensor-id={config['sensor_id']}",
                f"wbmode={config['wbmode']}",
                f"saturation={config['isp_saturation']}", "!",
                "video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1", "!",
                "nvvidconv", f"flip-method={config['flip_method']}", "!",
                "video/x-raw,format=I420", "!",
                "videobalance",
                f"contrast={config['contrast']}",
                f"brightness={config['brightness']}",
                f"saturation={config['saturation']}", "!",
                "jpegenc", "quality=85", "!",
                "fdsink", "fd=1",
            ]
            active_backend = "nvarguscamerasrc (Jetson ISP)"
            proc_capture = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=65536)
            return

        # Raspberry Pi 5 / Linux: try Picamera2 first, then rpicam-vid MJPEG, then libcamerasrc
        try:
            from picamera2 import Picamera2
            from libcamera import Transform, controls

            cams = Picamera2.global_camera_info()
            if cams and int(config["sensor_id"]) < len(cams):
                cam = Picamera2(camera_num=int(config["sensor_id"]))
                rot180 = int(config["flip_method"]) == 2
                vcfg = cam.create_video_configuration(
                    main={"size": (1280, 720), "format": "RGB888"},
                    transform=Transform(hflip=int(rot180), vflip=int(rot180)),
                    buffer_count=4,
                )
                cam.configure(vcfg)
                ctrls = {
                    "Contrast": max(0.0, float(config["contrast"])),
                    "Brightness": max(-1.0, min(1.0, float(config["brightness"]))),
                    "Saturation": max(0.0, float(config["saturation"])),
                }
                awb_map = {1: "Auto", 2: "Tungsten", 3: "Fluorescent", 4: "Indoor", 5: "Daylight"}
                awb_attr = awb_map.get(int(config["wbmode"]), "Auto")
                if hasattr(controls.AwbModeEnum, awb_attr):
                    ctrls["AwbMode"] = getattr(controls.AwbModeEnum, awb_attr)
                if "AfMode" in (getattr(cam, "camera_controls", {}) or {}):
                    ctrls["AfMode"] = controls.AfModeEnum.Continuous
                try:
                    cam.set_controls(ctrls)
                except Exception:
                    pass
                cam.start()
                picam2_obj = cam
                active_backend = "Picamera2 (Pi 5 libcamera)"
                print(f"[INFO] Started {active_backend} CAM{config['sensor_id']}")
                return
        except Exception as exc:
            print(f"[INFO] Picamera2 preview fallback ({exc}); trying rpicam-vid...")

        rpicam_exe = shutil.which("rpicam-vid") or shutil.which("libcamera-vid")
        if rpicam_exe:
            cmd = [
                rpicam_exe,
                "--camera", str(config["sensor_id"]),
                "--codec", "mjpeg",
                "-t", "0",
                "--width", "1280",
                "--height", "720",
                "--framerate", "25",
                "--awb", _awb_name(config["wbmode"]),
                "--contrast", f"{float(config['contrast']):.2f}",
                "--brightness", f"{float(config['brightness']):.2f}",
                "--saturation", f"{float(config['saturation']):.2f}",
                "--nopreview",
                "--flush",
                "-o", "-",
            ]
            if int(config["flip_method"]) == 2:
                cmd.extend(["--hflip", "--vflip"])
            active_backend = f"{Path(rpicam_exe).name} (MJPEG pipe)"
            proc_capture = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=65536)
            print(f"[INFO] Started {active_backend}")
            return

        gst_bin = shutil.which("gst-launch-1.0")
        if gst_bin:
            cmd = [gst_bin, "-q", "libcamerasrc", "!", "video/x-raw,width=1280,height=720,framerate=25/1", "!"]
            if int(config["flip_method"]) == 2:
                cmd.extend(["videoflip", "method=rotate-180", "!"])
            cmd.extend([
                "videobalance",
                f"contrast={config['contrast']}",
                f"brightness={config['brightness']}",
                f"saturation={config['saturation']}",
                "!",
                "videoconvert", "!", "jpegenc", "quality=85", "!", "fdsink", "fd=1",
            ])
            active_backend = "GStreamer libcamerasrc"
            proc_capture = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=65536)
            return

        active_backend = "No CSI camera backend found"
        print("[ERROR] Neither picamera2, rpicam-vid, nor gst-launch-1.0 libcamerasrc is available.")


def capture_worker():
    global current_frame_bytes, running, proc_capture, picam2_obj
    import cv2

    start_capture_process()
    buffer = bytearray()
    snapshot_path = "/tmp/picam3_preview.jpg"

    while running:
        if picam2_obj is not None:
            try:
                frame = picam2_obj.capture_array("main")
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    frame_data = buf.tobytes()
                    with frame_lock:
                        current_frame_bytes = frame_data
                    try:
                        with open(snapshot_path, "wb") as f:
                            f.write(frame_data)
                    except Exception:
                        pass
            except Exception:
                time.sleep(0.05)
            continue

        if proc_capture is None or proc_capture.poll() is not None:
            time.sleep(0.1)
            continue

        try:
            chunk = proc_capture.stdout.read(16384)
            if not chunk:
                time.sleep(0.01)
                continue
            buffer.extend(chunk)

            while True:
                start = buffer.find(b"\xff\xd8")
                if start == -1:
                    buffer.clear()
                    break
                end = buffer.find(b"\xff\xd9", start + 2)
                if end == -1:
                    if start > 0:
                        del buffer[:start]
                    break

                frame_data = bytes(buffer[start:end + 2])
                del buffer[:end + 2]

                with frame_lock:
                    current_frame_bytes = frame_data

                try:
                    with open(snapshot_path, "wb") as f:
                        f.write(frame_data)
                except Exception:
                    pass
        except Exception:
            time.sleep(0.05)


class StreamHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        global current_frame_bytes, config
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        if path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Pi CSI Camera - Live Preview & Color Calibration</title>
    <style>
        :root {{
            --bg-base: #090d16; --bg-card: #131b2e; --bg-sub: #1e293b;
            --primary: #38bdf8; --accent: #10b981; --border: #334155;
            --text-main: #f8fafc; --text-muted: #94a3b8;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            background: var(--bg-base); color: var(--text-main);
            margin: 0; padding: 20px; display: flex; flex-direction: column; align-items: center;
        }}
        .container {{
            max-width: 980px; width: 100%; background: var(--bg-card);
            border-radius: 16px; padding: 24px; border: 1px solid var(--border);
        }}
        .header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px; }}
        h1 {{ margin: 0; font-size: 22px; color: var(--primary); }}
        .badge {{
            display: inline-flex; align-items: center; gap: 8px;
            background: rgba(16, 185, 129, 0.15); border: 1px solid var(--accent);
            color: var(--accent); padding: 5px 14px; border-radius: 9999px;
            font-weight: 700; font-size: 12px; text-transform: uppercase;
        }}
        .feed-frame {{ background: #000; border-radius: 12px; overflow: hidden; border: 2px solid var(--border); }}
        img.video-feed {{ width: 100%; height: auto; display: block; }}
        .panel {{ margin-top: 20px; background: var(--bg-sub); border-radius: 12px; padding: 16px 20px; border: 1px solid var(--border); }}
        .btn-group {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; }}
        button.btn {{
            background: #27354a; color: #f1f5f9; border: 1px solid var(--border);
            padding: 9px 16px; border-radius: 8px; font-size: 13px; font-weight: 600; cursor: pointer;
        }}
        button.btn:hover {{ border-color: var(--primary); }}
        .sliders-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }}
        .slider-label {{ display: flex; justify-content: space-between; font-size: 12px; color: var(--text-muted); }}
        .info-bar {{ display: flex; justify-content: space-between; font-size: 12px; color: var(--text-muted); margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Raspberry Pi CSI Camera Preview</h1>
            <div class="badge">720p Live · {active_backend}</div>
        </div>
        <div class="feed-frame">
            <img class="video-feed" id="liveFeed" src="/stream.mjpg" alt="Pi CSI Camera Feed">
        </div>
        <div class="panel">
            <div class="btn-group">
                <button class="btn" onclick="applyPreset('neutral')">Neutral Calibrated</button>
                <button class="btn" onclick="applyPreset('vibrant')">Vibrant</button>
                <button class="btn" onclick="applyPreset('daylight')">Daylight</button>
                <button class="btn" onclick="toggleFlip()">Flip 180°</button>
                <a href="/snapshot.jpg" target="_blank" style="text-decoration:none;"><button class="btn">Snapshot</button></a>
            </div>
            <div class="sliders-grid">
                <div>
                    <div class="slider-label">Saturation <span id="lblSat">{config['saturation']:.2f}</span></div>
                    <input type="range" id="rngSat" min="0.5" max="2.0" step="0.05" value="{config['saturation']:.2f}" onchange="updateSettings()">
                </div>
                <div>
                    <div class="slider-label">Contrast <span id="lblContrast">{config['contrast']:.2f}</span></div>
                    <input type="range" id="rngContrast" min="0.8" max="2.0" step="0.05" value="{config['contrast']:.2f}" onchange="updateSettings()">
                </div>
                <div>
                    <div class="slider-label">Brightness <span id="lblBright">{config['brightness']:.2f}</span></div>
                    <input type="range" id="rngBright" min="-0.25" max="0.25" step="0.01" value="{config['brightness']:.2f}" onchange="updateSettings()">
                </div>
            </div>
            <div class="info-bar">
                <div>Backend: <strong>{active_backend}</strong></div>
                <div id="statusMsg">Ready</div>
            </div>
        </div>
    </div>
    <script>
        let currentFlip = {config['flip_method']};
        function applyPreset(type) {{
            let wb = 1, sat = 1.0, con = 1.0, bright = 0.0;
            if (type === 'vibrant') {{ sat = 1.35; con = 1.25; bright = 0.0; }}
            else if (type === 'daylight') {{ wb = 5; sat = 1.15; con = 1.10; bright = 0.0; }}
            document.getElementById('rngSat').value = sat;
            document.getElementById('rngContrast').value = con;
            document.getElementById('rngBright').value = bright;
            sendConfig(wb, sat, con, bright, currentFlip);
        }}
        function toggleFlip() {{ currentFlip = (currentFlip === 2) ? 0 : 2; updateSettings(); }}
        function updateSettings() {{
            sendConfig(1,
                parseFloat(document.getElementById('rngSat').value),
                parseFloat(document.getElementById('rngContrast').value),
                parseFloat(document.getElementById('rngBright').value),
                currentFlip);
        }}
        function sendConfig(wb, sat, con, bright, flip) {{
            document.getElementById('lblSat').innerText = sat.toFixed(2);
            document.getElementById('lblContrast').innerText = con.toFixed(2);
            document.getElementById('lblBright').innerText = bright.toFixed(2);
            document.getElementById('statusMsg').innerText = 'Applying...';
            fetch(`/api/config?wbmode=${{wb}}&saturation=${{sat}}&contrast=${{con}}&brightness=${{bright}}&flip=${{flip}}`)
                .then(r => r.json())
                .then(() => {{
                    document.getElementById('statusMsg').innerText = 'Applied';
                    setTimeout(() => {{ document.getElementById('liveFeed').src = '/stream.mjpg?t=' + Date.now(); }}, 300);
                }});
        }}
    </script>
</body>
</html>"""
            self.wfile.write(html.encode("utf-8"))
            return

        elif path == "/api/config":
            query = parse_qs(parsed_url.query)
            try:
                if "wbmode" in query:
                    config["wbmode"] = int(query["wbmode"][0])
                if "flip" in query:
                    config["flip_method"] = int(query["flip"][0])
                if "contrast" in query:
                    config["contrast"] = float(query["contrast"][0])
                if "brightness" in query:
                    config["brightness"] = float(query["brightness"][0])
                if "saturation" in query:
                    config["saturation"] = float(query["saturation"][0])
                start_capture_process()
                resp = {"status": "ok", "config": config, "backend": active_backend}
            except Exception as e:
                resp = {"status": "error", "message": str(e)}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))
            return

        elif path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            while running:
                with frame_lock:
                    frame = current_frame_bytes
                if frame is None:
                    time.sleep(0.02)
                    continue
                try:
                    self.wfile.write(b"--frame\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame)))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.033)
                except (BrokenPipeError, ConnectionResetError):
                    break

        elif path == "/snapshot.jpg":
            with frame_lock:
                frame = current_frame_bytes
            if frame is not None:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)
            else:
                self.send_response(503)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()


def main():
    global running
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-id", type=int, default=0, help="CSI port index (0 or 1)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP server port")
    args = parser.parse_args()
    config["sensor_id"] = args.sensor_id

    print("[INFO] Starting Pi CSI Camera preview worker...")
    t = threading.Thread(target=capture_worker, daemon=True)
    t.start()
    time.sleep(1.0)
    server = HTTPServer(("0.0.0.0", args.port), StreamHandler)
    print(f"[SUCCESS] Preview server active at http://0.0.0.0:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[INFO] Shutting down...")
        running = False
        _stop_capture_handles()
        server.server_close()


if __name__ == "__main__":
    main()
