"""SIYI Gimbal & Camera SDK UDP Protocol Adapter.

Implements the vendor binary communication protocol (STX 0x55 0x66, CRC-16/XMODEM)
for SIYI A8 mini, ZR10, ZR30, and ZT30 series cameras.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import socket
import struct
import threading
import time
from typing import Any, Optional

SIYI_DEFAULT_IP = "192.168.144.25"
SIYI_DEFAULT_PORT = 37260

# SIYI Command IDs
CMD_FIRMWARE_VER = 0x01
CMD_HARDWARE_ID = 0x02
CMD_AUTOFOCUS = 0x04
CMD_MANUAL_ZOOM = 0x05
CMD_MANUAL_FOCUS = 0x06
CMD_GIMBAL_ROTATION = 0x07
CMD_GIMBAL_SPEED = 0x07  # Protocol standard for rotational control
CMD_CENTER = 0x08
CMD_LOOK_DOWN = 0x09
CMD_ACQUIRE_ATTITUDE = 0x0D
CMD_SET_ATTITUDE = 0x0E
CMD_ABSOLUTE_ZOOM = 0x0F  # Absolute Zoom and Auto Focus
CMD_PHOTO_RECORD = 0x12
CMD_MAX_ZOOM = 0x16

ANGLE_UNITS_PER_DEG = 10.0  # SIYI protocol encodes angles as 0.1 deg (degrees * 10)


def crc16_xmodem(data: bytes) -> int:
    """Computes CRC-16/XMODEM checksum: poly=0x1021, init=0x0000."""
    crc = 0x0000
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


@dataclass
class GimbalAttitude:
    """Attitude feedback in degrees."""
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    timestamp: float = 0.0


@dataclass
class CameraStatus:
    """Hardware and operational status of the SIYI camera."""
    connected: bool = False
    firmware_version: str = "Unknown"
    hardware_id: str = "Unknown"
    model_detected: str = "Unknown"
    optical_zoom_supported: bool = False
    digital_zoom_supported: bool = True
    current_zoom_level: float = 1.0
    max_zoom_level: float = 6.0
    attitude: GimbalAttitude = field(default_factory=GimbalAttitude)


class SiyiAdapter:
    """Client for controlling SIYI gimbal cameras over UDP network protocol."""

    def __init__(
        self,
        host: str = SIYI_DEFAULT_IP,
        port: int = SIYI_DEFAULT_PORT,
        camera_model: str = "siyi_a8_mini",
        command_timeout: float = 1.0,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.camera_model = camera_model.lower()
        self.command_timeout = command_timeout
        self.logger = logger or logging.getLogger(__name__)

        self._sock: Optional[socket.socket] = None
        self._seq = 0
        self._lock = threading.Lock()
        self._status = CameraStatus()
        self._last_cmd_time = 0.0
        self._stop_timer: Optional[threading.Timer] = None

        # Model capabilities
        if "zr" in self.camera_model or "zt" in self.camera_model:
            self._status.optical_zoom_supported = True
        else:
            self._status.optical_zoom_supported = False

    def _build_packet(self, cmd_id: int, data: bytes = b"", need_ack: bool = True) -> bytes:
        ctrl = 0x01 if need_ack else 0x00
        self._seq = (self._seq + 1) & 0xFFFF
        header_body = b"\x55\x66" + bytes([ctrl]) + struct.pack("<HH", len(data), self._seq) + bytes([cmd_id]) + data
        crc = crc16_xmodem(header_body)
        return header_body + struct.pack("<H", crc)

    def connect(self) -> bool:
        """Initializes UDP socket and attempts communication with the SIYI camera."""
        with self._lock:
            try:
                if self._sock is not None:
                    self._sock.close()
                self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self._sock.settimeout(self.command_timeout)
                self.logger.info("Connecting to SIYI camera at %s:%d...", self.host, self.port)

                # Query firmware and hardware version to verify connectivity
                self._status.connected = False
                version = self._query_firmware()
                if version:
                    self._status.connected = True
                    self._status.firmware_version = version
                    self.logger.info("SIYI Camera connected! Firmware: %s", version)
                    return True
                else:
                    self.logger.info("SIYI camera ready over UDP at %s:%d (fire-and-forget enabled)", self.host, self.port)
                    self._status.connected = True
                    return True
            except Exception as exc:
                self.logger.error("Exception connecting to SIYI camera: %s", exc)
                return False

    def disconnect(self) -> None:
        """Closes socket communication."""
        with self._lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
            self._status.connected = False
            self.logger.info("SIYI Camera adapter disconnected.")

    def _send_receive(self, cmd_id: int, data: bytes = b"", max_retries: int = 2) -> Optional[bytes]:
        if self._sock is None:
            return None

        packet = self._build_packet(cmd_id, data, need_ack=True)
        for attempt in range(max_retries):
            try:
                self._sock.sendto(packet, (self.host, self.port))
                self._last_cmd_time = time.time()
                resp, _ = self._sock.recvfrom(1024)
                if len(resp) >= 8 and resp[0] == 0x55 and resp[1] == 0x66:
                    resp_cmd = resp[7]
                    if resp_cmd == cmd_id:
                        data_len = struct.unpack("<H", resp[3:5])[0]
                        payload = resp[8 : 8 + data_len]
                        return payload
            except socket.timeout:
                continue
            except Exception as exc:
                self.logger.debug("SIYI command 0x%02X failed: %s", cmd_id, exc)
                break
        return None

    def _send_fire_and_forget(self, cmd_id: int, data: bytes = b"") -> None:
        if self._sock is None:
            try:
                self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self._sock.settimeout(self.command_timeout)
            except Exception:
                return
        packet = self._build_packet(cmd_id, data, need_ack=False)
        try:
            self._sock.sendto(packet, (self.host, self.port))
            self._last_cmd_time = time.time()
        except Exception as exc:
            self.logger.debug("Failed sending command 0x%02X: %s", cmd_id, exc)

    def _query_firmware(self) -> Optional[str]:
        resp = self._send_receive(CMD_FIRMWARE_VER, max_retries=2)
        if resp and len(resp) >= 4:
            # Format: major.minor.patch
            return f"v{resp[0]}.{resp[1]}.{resp[2]}"
        return None

    def get_camera_status(self) -> CameraStatus:
        """Returns the current cached status."""
        return self._status

    def is_optical_zoom_supported(self) -> bool:
        """Checks if current camera model supports optical zoom."""
        return bool(self._status.optical_zoom_supported)

    def is_digital_zoom_supported(self) -> bool:
        """Checks if current camera model supports digital zoom."""
        return True

    def query_zoom_level(self) -> Optional[float]:
        """Queries live zoom multiple from the SIYI camera (CMD 0x05, 0x00)."""
        resp = self._send_receive(CMD_MANUAL_ZOOM, b"\x00", max_retries=1)
        if resp and len(resp) >= 2:
            val = struct.unpack("<H", resp[:2])[0] / 10.0
            if 1.0 <= val <= max(self._status.max_zoom_level, 30.0):
                self._status.current_zoom_level = round(val, 1)
                return float(self._status.current_zoom_level)
        return None

    def get_gimbal_attitude(self) -> Optional[GimbalAttitude]:
        """Queries the live gimbal attitude from the camera (CMD 0x0D)."""
        resp = self._send_receive(CMD_ACQUIRE_ATTITUDE, max_retries=1)
        if resp and len(resp) >= 6:
            # SIYI attitude: yaw (int16), pitch (int16), roll (int16) in 0.1 degrees
            yaw_raw, pitch_raw, roll_raw = struct.unpack("<hhh", resp[:6])
            att = GimbalAttitude(
                yaw=float(yaw_raw) / ANGLE_UNITS_PER_DEG,
                pitch=float(pitch_raw) / ANGLE_UNITS_PER_DEG,
                roll=float(roll_raw) / ANGLE_UNITS_PER_DEG,
                timestamp=time.time(),
            )
            self._status.attitude = att
            return att
        return None

    def center(self) -> None:
        """Recenters the gimbal to forward/level position (CMD 0x08)."""
        self.logger.info("SIYI: Recentering gimbal...")
        self._send_fire_and_forget(CMD_CENTER, b"\x01")

    def set_attitude(self, yaw_deg: float, pitch_deg: float) -> None:
        """Commands absolute gimbal attitude (CMD 0x0E).
        
        yaw_deg: -135 to +135
        pitch_deg: -90 (down) to +25 (up)
        """
        yaw_units = int(round(max(-135.0, min(135.0, yaw_deg)) * ANGLE_UNITS_PER_DEG))
        pitch_units = int(round(max(-90.0, min(25.0, pitch_deg)) * ANGLE_UNITS_PER_DEG))
        data = struct.pack("<hh", yaw_units, pitch_units)
        self.logger.debug("SIYI: Set attitude yaw=%.1f deg, pitch=%.1f deg", yaw_deg, pitch_deg)
        self._send_fire_and_forget(CMD_SET_ATTITUDE, data)

    def set_gimbal_speed(self, yaw_speed: int, pitch_speed: int) -> None:
        """Commands continuous rotational rate in range [-100, 100] (CMD 0x07)."""
        ys = max(-100, min(100, int(yaw_speed)))
        ps = max(-100, min(100, int(pitch_speed)))
        self._send_fire_and_forget(CMD_GIMBAL_ROTATION, struct.pack("<bb", ys, ps))

    def pulse_gimbal_rotation(self, yaw_speed: int, pitch_speed: int, duration_sec: float = 0.25) -> None:
        """Sends a timed rotational motion burst and automatically halts."""
        with self._lock:
            if self._stop_timer:
                self._stop_timer.cancel()
                self._stop_timer = None
        self.set_gimbal_speed(yaw_speed, pitch_speed)
        timer = threading.Timer(duration_sec, lambda: self.set_gimbal_speed(0, 0))
        timer.daemon = True
        with self._lock:
            self._stop_timer = timer
        timer.start()

    def stop_gimbal(self) -> None:
        """Stops all gimbal rotational motion immediately."""
        with self._lock:
            if self._stop_timer:
                self._stop_timer.cancel()
                self._stop_timer = None
        self.set_gimbal_speed(0, 0)

    def set_absolute_zoom(self, zoom_level: float) -> float:
        """Commands camera to set an exact zoom multiple with automatic focus (CMD 0x0F).
        
        Clamps between 1.0x and max_zoom_level (6.0x). Returns the commanded level.
        """
        target = round(max(1.0, min(self._status.max_zoom_level, float(zoom_level))), 1)
        z_int = int(target)
        z_frac = int(round((target - z_int) * 10))
        self.logger.info("SIYI: Setting absolute zoom to %.1fx (payload=[%d, %d]) with autofocus", target, z_int, z_frac)
        self._send_fire_and_forget(CMD_ABSOLUTE_ZOOM, bytes([z_int, z_frac]))
        self._status.current_zoom_level = target
        return target

    def step_zoom(self, delta: float = 0.2) -> float:
        """Smoothly steps zoom level by delta (+/-) with autofocus.
        
        Ensures discrete, predictable magnification steps without overshooting to max/min.
        """
        with self._lock:
            curr = self._status.current_zoom_level
            new_level = round(curr + delta, 1)
            return self.set_absolute_zoom(new_level)

    def zoom_in(self, step: float = 0.2) -> float:
        """Smoothly increments zoom in by step (default 0.2x) with autofocus."""
        return self.step_zoom(abs(step))

    def zoom_out(self, step: float = 0.2) -> float:
        """Smoothly decrements zoom out by step (default 0.2x) with autofocus."""
        return self.step_zoom(-abs(step))

    def reset_zoom(self) -> float:
        """Resets camera zoom to 1.0x (wide-angle overview) with autofocus."""
        return self.set_absolute_zoom(1.0)

    def stop_zoom(self) -> None:
        """Commands camera to stop continuous zooming (CMD 0x05, 0)."""
        self._send_fire_and_forget(CMD_MANUAL_ZOOM, b"\x00")

    def trigger_autofocus(self) -> None:
        """Commands auto-focus routine (CMD 0x04)."""
        self.logger.info("SIYI: Trigger autofocus")
        self._send_fire_and_forget(CMD_AUTOFOCUS, b"\x01")

    def pulse_manual_focus(self, direction: int, duration_sec: float = 0.2) -> None:
        """Nudges manual focus (+1 for Far/Infinity, -1 for Near/Macro) and auto-halts."""
        cmd_val = 1 if direction > 0 else -1
        self.logger.info("SIYI: Nudging manual focus %s", "FAR (+)" if cmd_val > 0 else "NEAR (-)")
        self._send_fire_and_forget(CMD_MANUAL_FOCUS, struct.pack("<b", cmd_val))

        def _halt_focus():
            self._send_fire_and_forget(CMD_MANUAL_FOCUS, b"\x00")

        t = threading.Timer(duration_sec, _halt_focus)
        t.daemon = True
        t.start()
