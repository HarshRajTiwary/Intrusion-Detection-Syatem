"""Serve the evidence gallery locally with ultra-lightweight live stream preview and byte-range video support."""
from __future__ import annotations
import argparse
from functools import partial
import http.server
import json
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlsplit

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from intrusion_system.events.evidence_writer import write_dashboard_files
from intrusion_system.monitoring.system_info import (
    build_info_from_app,
    build_info_from_startup,
    build_standalone_info,
)

# Shared low-resource live preview, camera control, and live system context
_latest_jpeg_frame: Optional[bytes] = None
_latest_frame_time: float = time.time()
_has_live_frame: bool = False
_last_client_request_time: float = time.time()
_frame_lock = threading.Lock()
_camera_controller: Optional[Any] = None
_hud_notifier: Optional[Any] = None
_app_instance: Optional[Any] = None
_startup_config: Optional[dict[str, Any]] = None
_server_port: int = 8080


def get_system_status() -> dict[str, Any]:
    """Returns truthful real-time status for the active pipeline, startup standby, or standalone gallery."""
    if _app_instance is not None:
        return build_info_from_app(_app_instance)
    if _startup_config is not None:
        return build_info_from_startup(_startup_config)
    return build_standalone_info()


def _generate_standby_frame(
    text: str = "WAITING FOR CAMERA FEED...",
    port: Optional[int] = None,
    info: Optional[dict[str, Any]] = None,
) -> bytes:
    """Generates an initial tactical standby image reflecting actual configured node/model info."""
    status = info or get_system_status()
    det = status.get("detector", {}) or {}
    cam = status.get("camera", {}) or {}
    port_num = port or (_startup_config or {}).get("port") or _server_port
    mode_tag = "LIVE" if status.get("pipeline_running") else ("STANDBY" if status.get("server_mode") == "standby" else "STANDALONE")
    model_line = f"MODEL: {det.get('model_name', 'Unknown')} ({det.get('model_file', 'Unknown')}) | {det.get('backend_label', 'Unknown')}"
    cam_line = f"CAMERA: {cam.get('label', 'Unknown')} ({cam.get('resolution', 'N/A')})"

    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:] = (20, 16, 12)
    cv2.rectangle(img, (8, 8), (631, 351), (120, 90, 20), 2)
    cv2.putText(img, "EDGE AI TACTICAL SURVEILLANCE NODE", (36, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2, cv2.LINE_AA)
    cv2.putText(img, text[:48], (36, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 210, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"SERVER ONLINE | PORT {port_num} | {mode_tag}", (36, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(img, model_line[:58], (36, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (80, 220, 120), 1, cv2.LINE_AA)
    cv2.putText(img, cam_line[:58], (36, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (140, 200, 240), 1, cv2.LINE_AA)
    ret, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return buf.tobytes() if ret else b""


def _refresh_standby_if_idle() -> None:
    global _latest_jpeg_frame, _latest_frame_time
    with _frame_lock:
        if not _has_live_frame:
            _latest_jpeg_frame = _generate_standby_frame()
            _latest_frame_time = time.time()


_latest_jpeg_frame = _generate_standby_frame()
_latest_frame_time = time.time()


def set_camera_controller(controller: Any, hud_notifier: Optional[Any] = None) -> None:
    """Registers the active CameraController and optional HUD notifier for web remote control."""
    global _camera_controller, _hud_notifier
    _camera_controller = controller
    _hud_notifier = hud_notifier


def set_startup_config(config: dict[str, Any]) -> None:
    """Registers startup parameters before IntrusionDetectionApp initializes."""
    global _startup_config, _server_port
    _startup_config = dict(config)
    if config.get("port"):
        _server_port = int(config["port"])
    _refresh_standby_if_idle()


def set_system_context(
    app: Any = None,
    camera_controller: Optional[Any] = None,
    hud_notifier: Optional[Any] = None,
) -> None:
    """Attaches the live IntrusionDetectionApp and camera controller to the dashboard server."""
    global _app_instance, _camera_controller, _hud_notifier
    _app_instance = app
    if camera_controller is not None:
        _camera_controller = camera_controller
    elif app is not None and hasattr(app, "camera_controller"):
        _camera_controller = app.camera_controller
    if hud_notifier is not None:
        _hud_notifier = hud_notifier
    _refresh_standby_if_idle()


def update_live_preview_frame(frame: np.ndarray, target_fps: float = 4.0, max_w: int = 640, quality: int = 60) -> None:
    """Updates downscaled preview JPEG in memory with rate-limiting and on-demand gating.
    
    Resource optimization:
    1. If no web client has requested a preview in the last 15s, returns immediately (0 CPU).
    2. Rate limits encoding to target_fps (e.g. 4 FPS: max 1 frame per 250ms).
    3. Downscales to max_w (640x360) using fast NEAREST interpolation (~0.3ms).
    4. Compresses with lower JPEG quality (60) for fast DCT and tiny bandwidth (~20KB/frame).
    """
    global _latest_jpeg_frame, _latest_frame_time, _has_live_frame
    now = time.time()

    # On-demand check: Skip work if no client is actively viewing the preview
    if now - _last_client_request_time > 15.0:
        return

    # Rate limiting check (always allow the first live frame to replace standby immediately)
    min_interval = 1.0 / max(1.0, float(target_fps))
    if _has_live_frame and (now - _latest_frame_time < min_interval):
        return

    if frame is None or frame.size == 0:
        return

    try:
        h, w = frame.shape[:2]
        if w > max_w:
            scale = max_w / float(w)
            new_w = max_w
            new_h = int(round(h * scale))
            preview = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        else:
            preview = frame

        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        ret, buf = cv2.imencode(".jpg", preview, encode_params)
        if ret:
            with _frame_lock:
                _latest_jpeg_frame = buf.tobytes()
                _latest_frame_time = now
                _has_live_frame = True
    except Exception:
        pass


class CustomHandler(http.server.SimpleHTTPRequestHandler):
    allowed_suffixes = {".html", ".css", ".js", ".jpg", ".jpeg", ".png", ".csv", ".mp4", ".webm", ".ico", ".mjpg"}

    def end_headers(self):
        clean_path = urlsplit(self.path).path.lower()
        if clean_path in ("/live_preview.jpg", "/preview.jpg", "/stream.mjpg", "/video_feed", "/live_feed"):
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        elif clean_path.endswith((".jpg", ".jpeg", ".png", ".mp4", ".webm", ".ico")):
            self.send_header("Cache-Control", "public, max-age=86400, immutable")
        else:
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'")
        super().end_headers()

    def log_message(self, format, *args):
        # Suppress routine 200/206/304 logs for static images, preview frames, and status polling
        if len(args) >= 2 and str(args[1]) in ("200", "206", "304"):
            req_line = str(args[0]) if len(args) > 0 else ""
            if any(ext in req_line for ext in (".jpg", ".jpeg", ".png", ".mjpg", "/stream", "/live_preview", "/api/status", "/api/system")):
                return
        super().log_message(format, *args)

    def do_HEAD(self):
        clean_path = urlsplit(self.path).path
        if clean_path in ("/live_preview.jpg", "/preview.jpg"):
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            return
        elif clean_path in ("/stream.mjpg", "/video_feed", "/live_feed"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            return
        elif clean_path in ("/api/status", "/api/system"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            return
        super().do_HEAD()

    def do_GET(self):
        global _last_client_request_time
        clean_path = urlsplit(self.path).path

        # Dynamic low-resource live video feed (MJPEG)
        if clean_path in ("/stream.mjpg", "/video_feed", "/live_feed"):
            _last_client_request_time = time.time()
            self._serve_mjpeg_stream()
            return

        # Single frame preview snapshot (JPEG)
        if clean_path in ("/live_preview.jpg", "/preview.jpg"):
            _last_client_request_time = time.time()
            self._serve_preview_snapshot()
            return

        # Live system status & configuration truth API
        if clean_path in ("/api/status", "/api/system"):
            self._handle_status_api()
            return

        # Remote gimbal & camera control API
        if clean_path in ("/api/gimbal", "/api/camera", "/gimbal"):
            self._handle_gimbal_api()
            return

        super().do_GET()

    def _handle_status_api(self):
        """Serves live truthful system, model, camera, tracker, hardware, and health info."""
        payload = json.dumps(get_system_status()).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, socket.error):
            pass

    def do_POST(self):
        clean_path = urlsplit(self.path).path
        if clean_path in ("/api/gimbal", "/api/camera", "/gimbal"):
            self._handle_gimbal_api()
            return
        self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _handle_gimbal_api(self):
        """Processes remote pan/tilt/zoom/focus commands from the web UI."""
        global _last_client_request_time
        _last_client_request_time = time.time()

        parsed = urlsplit(self.path)
        params = parse_qs(parsed.query)
        action = params.get("action", [""])[0].lower()
        step_param = params.get("step", [None])[0]
        zoom_param = params.get("zoom", [None])[0]

        # If POST, check JSON body as well
        if self.command == "POST":
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > 0:
                    body = self.rfile.read(length).decode("utf-8")
                    data = json.loads(body)
                    if not action:
                        action = str(data.get("action", "")).lower()
                    if step_param is None and "step" in data:
                        step_param = data.get("step")
                    if zoom_param is None and "zoom" in data:
                        zoom_param = data.get("zoom")
            except Exception:
                pass

        try:
            step = max(0.05, min(3.0, float(step_param))) if step_param is not None else 0.2
        except (TypeError, ValueError):
            step = 0.2

        resp = {"status": "ok", "action": action}
        ctrl = _camera_controller
        has_siyi = bool(ctrl is not None and getattr(ctrl, "siyi_adapter", None) is not None)
        has_digital = bool(ctrl is not None and getattr(ctrl, "digital_source", None) is not None and not has_siyi)

        def _digital_pan_msg(direction: str) -> str:
            zs = ctrl.get_zoom_status() if hasattr(ctrl, "get_zoom_status") else {}
            zlvl = float(zs.get("zoom_level", 1.0))
            px = float(zs.get("pan_x", 0.0))
            py = float(zs.get("pan_y", 0.0))
            resp.update({"zoom": zlvl, "pan_x": px, "pan_y": py, "zoom_mode": zs.get("mode", "digital_roi")})
            if zlvl <= 1.001:
                return "WIDE 1.0× (ZOOM IN TO PAN ROI)"
            return f"ROI {direction} [{px:+.1f}, {py:+.1f}] @ {zlvl:.1f}×"

        def _zoom_resp_payload(lvl: float, reset: bool = False) -> None:
            zs = ctrl.get_zoom_status() if hasattr(ctrl, "get_zoom_status") else {}
            resp.update({
                "zoom": lvl,
                "zoom_mode": zs.get("mode", "optical" if has_siyi else "digital_roi"),
                "pan_x": zs.get("pan_x", 0.0),
                "pan_y": zs.get("pan_y", 0.0),
                "autofocus_supported": bool(zs.get("autofocus_supported", has_siyi)),
            })
            if has_siyi or not has_digital:
                if reset or lvl <= 1.001:
                    resp["msg"] = "ZOOM RESET: 1.0× (WIDE)" if reset else f"ZOOM: {lvl:.1f}× [AUTO-FOCUSED]"
                else:
                    resp["msg"] = f"ZOOM: {lvl:.1f}× [AUTO-FOCUSED]"
            else:
                if reset or lvl <= 1.001:
                    resp["msg"] = "DIGITAL ZOOM: 1.0× (WIDE)"
                else:
                    resp["msg"] = f"DIGITAL ZOOM: {lvl:.1f}× (ARROWS PAN)"

        if action in ("left", "pan_left"):
            if ctrl:
                yaw, pitch = ctrl.manual_nudge(delta_yaw=-5.0, delta_pitch=0.0)
                resp.update({
                    "yaw": yaw,
                    "pitch": pitch,
                    "msg": _digital_pan_msg("LEFT") if has_digital else f"PAN LEFT (-5°) [{yaw:+.1f}°, {pitch:+.1f}°]",
                })
            else:
                resp["msg"] = "PAN LEFT (-5°)"
        elif action in ("right", "pan_right"):
            if ctrl:
                yaw, pitch = ctrl.manual_nudge(delta_yaw=+5.0, delta_pitch=0.0)
                resp.update({
                    "yaw": yaw,
                    "pitch": pitch,
                    "msg": _digital_pan_msg("RIGHT") if has_digital else f"PAN RIGHT (+5°) [{yaw:+.1f}°, {pitch:+.1f}°]",
                })
            else:
                resp["msg"] = "PAN RIGHT (+5°)"
        elif action in ("up", "tilt_up"):
            if ctrl:
                yaw, pitch = ctrl.manual_nudge(delta_yaw=0.0, delta_pitch=+5.0)
                resp.update({
                    "yaw": yaw,
                    "pitch": pitch,
                    "msg": _digital_pan_msg("UP") if has_digital else f"TILT UP (+5°) [{yaw:+.1f}°, {pitch:+.1f}°]",
                })
            else:
                resp["msg"] = "TILT UP (+5°)"
        elif action in ("down", "tilt_down"):
            if ctrl:
                yaw, pitch = ctrl.manual_nudge(delta_yaw=0.0, delta_pitch=-5.0)
                resp.update({
                    "yaw": yaw,
                    "pitch": pitch,
                    "msg": _digital_pan_msg("DOWN") if has_digital else f"TILT DOWN (-5°) [{yaw:+.1f}°, {pitch:+.1f}°]",
                })
            else:
                resp["msg"] = "TILT DOWN (-5°)"
        elif action in ("center", "recenter"):
            if ctrl:
                yaw, pitch = ctrl.center_gimbal()
                resp.update({
                    "yaw": yaw,
                    "pitch": pitch,
                    "msg": _digital_pan_msg("CENTERED") if has_digital else f"RECENTERED [{yaw:+.1f}°, {pitch:+.1f}°]",
                })
            else:
                resp["msg"] = "RECENTERED"
        elif action in ("zoom_in", "zoom+"):
            if ctrl:
                lvl = ctrl.manual_zoom_in(step=step)
                _zoom_resp_payload(lvl)
            else:
                resp["msg"] = f"ZOOM IN (+{step:.1f}×)"
        elif action in ("zoom_out", "zoom-"):
            if ctrl:
                lvl = ctrl.manual_zoom_out(step=step)
                _zoom_resp_payload(lvl)
            else:
                resp["msg"] = f"ZOOM OUT (-{step:.1f}×)"
        elif action in ("set_zoom", "zoom"):
            try:
                target_zoom = float(zoom_param) if zoom_param is not None else 1.0
            except (TypeError, ValueError):
                target_zoom = 1.0
            if ctrl and hasattr(ctrl, "set_zoom"):
                lvl = ctrl.set_zoom(target_zoom)
                _zoom_resp_payload(lvl, reset=(lvl <= 1.001))
            else:
                resp["msg"] = f"SET ZOOM: {target_zoom:.1f}×"
        elif action in ("zoom_reset", "zoom_1x", "reset_zoom"):
            if ctrl:
                lvl = ctrl.reset_zoom()
                _zoom_resp_payload(lvl, reset=True)
            else:
                resp["msg"] = "ZOOM RESET: 1.0×"
        elif action in ("autofocus", "af"):
            af_ok = has_siyi or bool(ctrl and ctrl.get_zoom_status().get("autofocus_supported", False))
            if af_ok:
                ctrl.manual_autofocus()
                resp["msg"] = "AUTOFOCUS TRIGGERED"
            elif has_digital:
                resp["msg"] = "FOCUS N/A (FIXED LENS / NO VCM MOTOR)"
            else:
                if ctrl:
                    ctrl.manual_autofocus()
                resp["msg"] = "AUTOFOCUS TRIGGERED"
        elif action in ("focus_near", "focus-"):
            af_ok = has_siyi or bool(ctrl and ctrl.get_zoom_status().get("autofocus_supported", False))
            if af_ok:
                ctrl.manual_focus_near()
                resp["msg"] = "FOCUS: NEAR (-)"
            elif has_digital:
                resp["msg"] = "FOCUS N/A (FIXED LENS / NO VCM MOTOR)"
            else:
                if ctrl:
                    ctrl.manual_focus_near()
                resp["msg"] = "FOCUS: NEAR (-)"
        elif action in ("focus_far", "focus+"):
            af_ok = has_siyi or bool(ctrl and ctrl.get_zoom_status().get("autofocus_supported", False))
            if af_ok:
                ctrl.manual_focus_far()
                resp["msg"] = "FOCUS: FAR (+)"
            elif has_digital:
                resp["msg"] = "FOCUS N/A (FIXED LENS / NO VCM MOTOR)"
            else:
                if ctrl:
                    ctrl.manual_focus_far()
                resp["msg"] = "FOCUS: FAR (+)"
        else:
            resp = {"status": "error", "error": f"Unknown action: {action}"}

        # Echo telemetry notice to on-screen HUD if available
        if _hud_notifier and "msg" in resp:
            try:
                _hud_notifier(f"WEB: {resp['msg']}")
            except Exception:
                pass

        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, socket.error):
            pass

    def _serve_preview_snapshot(self):
        """Serves a single downscaled snapshot from memory."""
        # Wait up to 0.5s if first frame is arriving
        start_wait = time.time()
        while _latest_jpeg_frame is None and time.time() - start_wait < 0.5:
            time.sleep(0.05)

        with _frame_lock:
            jpeg = _latest_jpeg_frame

        if jpeg is None:
            self.send_response(204)
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(jpeg)))
        self.send_header("Pragma", "no-cache")
        self.end_headers()
        try:
            self.wfile.write(jpeg)
        except (BrokenPipeError, ConnectionResetError, socket.error):
            pass

    def _serve_mjpeg_stream(self):
        """Streams multi-part JPEG throttled to ~4 FPS for ultra-low Jetson CPU load."""
        global _last_client_request_time
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()

        last_delivered_time = 0.0
        try:
            while True:
                _last_client_request_time = time.time()
                with _frame_lock:
                    jpeg = _latest_jpeg_frame
                    ts = _latest_frame_time

                if jpeg is not None and ts > last_delivered_time:
                    last_delivered_time = ts
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()

                # Sleep 250ms = 4 FPS max streaming rate
                time.sleep(0.25)
        except (BrokenPipeError, ConnectionResetError, socket.error):
            pass

    def send_head(self):
        self._bytes_remaining = None
        requested = unquote(urlsplit(self.path).path)
        if requested in ("/", "/index.html", "/detected_intruder/live_dashboard.html", "/detected_intruder/index.html", "/detected_intruder/"):
            requested = "/live_dashboard.html"
        parts = requested.lstrip("/").split("/")
        if any(part.startswith(".") or ":" in part or "\\" in part for part in parts):
            self.send_error(403)
            return None
        root = Path(self.directory).resolve()
        lexical = root.joinpath(*parts)
        path = lexical.resolve()
        if (not path.is_relative_to(root) or path != lexical
                or not path.is_file() or path.suffix.lower() not in self.allowed_suffixes):
            self.send_error(404)
            return None
        try:
            stream = path.open("rb")
        except OSError:
            self.send_error(404)
            return None
        size = path.stat().st_size
        start, end = 0, size - 1
        requested_range = self.headers.get("Range")
        if requested_range:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested_range.strip())
            try:
                if not match or not any(match.groups()) or size == 0:
                    raise ValueError
                left, right = match.groups()
                if left:
                    start = int(left)
                    end = min(int(right), size - 1) if right else size - 1
                else:
                    suffix = int(right)
                    if suffix <= 0:
                        raise ValueError
                    start = max(0, size - suffix)
                if start > end or start >= size:
                    raise ValueError
            except ValueError:
                stream.close()
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
        self.send_response(206 if requested_range else 200)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if requested_range:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        stream.seek(start)
        self._bytes_remaining = end - start + 1
        return stream

    def copyfile(self, source, outputfile):
        remaining = self._bytes_remaining
        while remaining and remaining > 0:
            chunk = source.read(min(65536, remaining))
            if not chunk:
                break
            try:
                outputfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, socket.error):
                break
            remaining -= len(chunk)


def run_server(port=8080, directory=REPO_ROOT / "detected_intruder", host="0.0.0.0"):
    global _server_port
    _server_port = int(port)
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=True)
    _refresh_standby_if_idle()
    # Always generate/refresh live_dashboard.html and index.html with truthful system info
    write_dashboard_files(root, system_info=get_system_status(), sync_index=True)
    handler = partial(CustomHandler, directory=str(root))
    class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    with _ReusableThreadingHTTPServer((host, port), handler) as server:
        print(f"Evidence gallery: http://{host}:{server.server_port}/\nServing: {root}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--directory", type=Path, default=REPO_ROOT / "detected_intruder")
    args = parser.parse_args()
    run_server(args.port, args.directory, args.host)
