# Raspberry Pi 5 Deployment Guide (CSI Camera + Edge AI Intrusion Detection)

This package adapts the full Intrusion Detection, Temporal Confirmation, Zone Evaluation, Evidence Capture, Web Dashboard, LoRa Telemetry, and Cloud Sync system to run natively on **Raspberry Pi 5** (Raspberry Pi OS 64-bit Bookworm / Trixie) with a **Raspberry Pi CSI Camera** (Camera Module 3 IMX708, Module 2 IMX219, HQ IMX477, or Global Shutter IMX296).

---

## 1. Hardware Connections

1. **CSI Camera Ribbon Cable (Pi 5)**:
   - Connect the Pi 5 CSI camera ribbon (22-pin on Pi 5 side -> 15-pin on camera module) to **CAM/DISP 0** (`sensor_id: 0`) or **CAM/DISP 1** (`sensor_id: 1`).
   - Make sure the Pi 5 is powered off when seating the CSI ribbon cable.
2. **Power Supply**:
   - Use the official **27W USB-C Power Supply** (`5V / 5A`) to avoid undervoltage throttling on Cortex-A76 cores.
3. **Optional SX1278 / RA-02 433 MHz LoRa Module (40-pin Header)**:
   - Uses standard physical `BOARD` pins (auto-selected via `rpi-lgpio` / `lgpio` on Pi 5's RP1 GPIO):
     - `SCK` -> Pin 23 (GPIO 11)
     - `MOSI` -> Pin 37 (GPIO 26)
     - `MISO` -> Pin 22 (GPIO 25)
     - `CS / NSS` -> Pin 24 (GPIO 8)
     - `RST` -> Pin 18 (GPIO 24)
   - If LoRa hardware is not attached, the system starts cleanly in standby/simulation mode without failing.

---

## 2. Verify CSI Camera on Pi 5

Before installing Python packages, confirm Raspberry Pi OS detects the CSI sensor:

```bash
rpicam-hello --list-cameras
```

If you see your sensor listed under `0 : imx708 ...` (or `1 : ...` for CAM1), the CSI interface is ready.
*(On Raspberry Pi OS Bookworm/Trixie, CSI camera auto-detect is enabled by default via `camera_auto_detect=1` in `/boot/firmware/config.txt`.)*

---

## 3. Install Dependencies

Unzip the archive on your Raspberry Pi 5 and run the automated setup script:

```bash
unzip intrusion_detection_pi5.zip
cd intrusion_detection_pi5
chmod +x run run.sh intrusion_detector start_siyi_surveillance picam3_preview.py scripts/*.sh
./scripts/install_dependencies.sh
```

What `install_dependencies.sh` does:
- Installs/verifies `python3-picamera2`, `python3-libcamera`, `rpicam-apps`, `python3-rpi-lgpio`, and `python3-lgpio`.
- Creates `.venv` with `--system-site-packages` so Pi OS `picamera2` / `libcamera` bindings work cleanly inside `.venv`.
- Preserves `numpy` ABI compatibility on Bookworm when needed.
- Installs `ultralytics`, `opencv-python`, `ncnn`, `onnxruntime`, etc.
- Automatically exports `yolo11n.pt` -> `yolo11n_ncnn_model` (imgsz 416) for fast ARM Cortex-A76 CPU inference.

---

## 4. Running on Raspberry Pi 5

### Start Live CSI Surveillance
```bash
# Default CAM0 port (with GUI if desktop display is attached, or headless over SSH)
./run --pi

# Headless / SSH mode (recommended for 24/7 operation; view via Web Dashboard)
./run --pi --no-gui

# If camera is plugged into the second CSI port (CAM1)
./run --pi --sensor-id 1

# If camera is mounted upside-down (180° flip)
./run --pi --flip 2
```

### Live Web Dashboard
Open in any browser on your LAN:
- `http://<PI5_IP>:8080/`
- Shows live MJPEG HUD preview (~4 FPS on-demand), real-time CPU/temperature/FPS telemetry, digital ROI zoom & pan controls, IMX708 VCM autofocus controls (when using Picamera2 with Camera Module 3), and captured intruder crops/overview gallery.

### Camera Calibration Preview Server
```bash
./run --preview
```

### Manual NCNN Model Export (for faster FPS)
```bash
./run --export-ncnn --model yolo11n.pt --imgsz 416
# Or for maximum FPS at lower resolution:
./run --export-ncnn --model yolo11n.pt --imgsz 320
```

### Diagnostics, Replay, Benchmark, & Tests
```bash
./run --diag
./run --test
./run --replay path/to/video.mp4
./run --benchmark 150
./run --status
```

### Enable 24/7 Auto-Start on Boot (systemd)
```bash
./run --enable-boot
./run --service-status
journalctl -u intrusion-detection -f
```

---

## 5. How Pi 5 CSI Acquisition Works (`PiLibcameraVideoSource`)

`intrusion_system/camera/video_source.py` automatically selects `PiLibcameraVideoSource` on Raspberry Pi 5 when `camera.type` is `"csi"`, `"pi"`, `"picam"`, or `"libcamera"`:
1. **`picamera2` (Primary)**: Uses `libcamera` `RGB888` stream (native BGR memory layout for OpenCV), supports CAM0/CAM1 (`sensor_id`), hardware 180° flip (`Transform`), AWB/brightness/contrast/saturation controls, and IMX708 VCM autofocus (`AfMode`, `autofocus_cycle`, manual `LensPosition`).
2. **`rpicam-vid` / `libcamera-vid` (Fallback)**: Pipes raw `--codec yuv420 --flush -o -` frames and converts `YUV2BGR_I420` via OpenCV. Works even inside isolated Python environments without `picamera2`.
3. **`gst-launch-1.0 libcamerasrc` (Tertiary Fallback)**: Captures raw BGR frames from `libcamerasrc`.
