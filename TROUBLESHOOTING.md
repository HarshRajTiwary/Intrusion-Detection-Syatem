> Historical document retained for reference. Current supported behavior, setup and verified results are in README.md and IMPROVEMENTS.md. Claims below are not current deployment validation.

# Troubleshooting Guide — Jetson + SIYI AI Intrusion Detection System

This guide outlines diagnostic procedures, symptom analysis, and step-by-step remedies for hardware, networking, vision, and system issues.

---

## 1. Video Acquisition & Camera Stream Failures

### Symptom: `Stream is UNREACHABLE` or `Failed to open video stream`
- **Cause**: Network interface on Jetson is not in the same subnet as the SIYI camera (`192.168.144.x`), or camera is unpowered.
- **Diagnostics**:
  ```bash
  # Check local network IP assignments
  ip addr show
  # Ping SIYI camera default IP
  ping -c 3 192.168.144.25
  # Probe RTSP TCP port
  nc -zv -w 2 192.168.144.25 8554
  ```
- **Remedies**:
  1. Assign static IP on Jetson ethernet interface connected to the SIYI camera:
     ```bash
     sudo ip addr add 192.168.144.100/24 dev eth0
     ```
  2. If using Wi-Fi or custom SIYI IP, update `camera.source` and `camera.control_host` in `config/config.yaml`.
  3. Run `./scripts/hardware_diagnostics.sh <camera_ip>` to verify connectivity.

### Symptom: `Stream has been frozen for > 3.0s`
- **Cause**: Camera encoder locked up, or network packet loss stalled the RTSP session.
- **Remedies**:
  - The pipeline automatically triggers a non-blocking reconnect with exponential backoff.
  - If using OpenCV default capture on high-latency links, switch to the hardware GStreamer pipeline in `config/config.yaml`:
    ```yaml
    camera:
      gstreamer_pipeline: "rtspsrc location=rtsp://192.168.144.25:8554/main.264 protocols=tcp latency=100 drop-on-latency=true ! rtph264depay ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink drop=true sync=false"
    ```

---

## 2. SIYI Camera Control & Gimbal Issues

### Symptom: `SIYI UDP Probe: TIMEOUT (No response from 192.168.144.25:37260)`
- **Cause**: Firewall blocking UDP port 37260, or camera firmware running an incompatible protocol mode.
- **Remedies**:
  1. Verify local firewall does not block outgoing/incoming UDP on port 37260:
     ```bash
     sudo ufw allow 37260/udp
     ```
  2. Verify camera is in SIYI SDK mode (not pure S.Bus or custom UART mode) using the SIYI Assistant software.
  3. The system gracefully activates **Digital Crop Fallback**: even without gimbal/zoom response, full overview and high-resolution target cutouts are captured.

### Symptom: Camera oscillates or continuously slews back and forth
- **Cause**: Control rate limit interval is too low or angular deadband is zero.
- **Remedies**:
  - In `config/config.yaml`, increase `camera_control.rate_limit_interval_sec` to `0.5` or `0.8`.
  - Ensure `camera_control.settle_time_seconds` is at least `1.2`.

---

## 3. Jetson Edge Compute & Memory Issues

### Symptom: Process killed by Linux OOM (Out of Memory) Killer on Jetson Nano
- **Cause**: Jetson Nano (4GB or 2GB) shares RAM between CPU and GPU. Allocating 640x640 batch buffers alongside system services can exhaust memory.
- **Remedies**:
  1. Add a swap file (minimum 4GB):
     ```bash
     sudo fallocate -l 4G /swapfile
     sudo chmod 600 /swapfile
     sudo mkswap /swapfile
     sudo swapon /swapfile
     ```
  2. Enable Motion Gating in `config/config.yaml`:
     ```yaml
     detection:
       enable_motion_gating: true
       imgsz: 384
     ```
     This bypasses deep neural network evaluation entirely during periods without motion.
  3. Switch to TensorRT FP16 engine (`models/yolov8n_nano_fp16.engine`). TensorRT reduces memory footprints by 60% compared to PyTorch.

### Symptom: Thermal Throttling / FPS Drop over Time
- **Cause**: Jetson heatsink fan not running or set to low-power profile.
- **Remedies**:
  1. Enable maximum performance mode:
     ```bash
     sudo nvpmodel -m 0
     sudo jetson_clocks
     ```
  2. If using active fan, force fan speed:
     ```bash
     sudo sh -c 'echo 255 > /sys/devices/pwm-fan/target_pwm'
     ```

---

## 4. Visual Scene Degradation & False Alarms

### Symptom: Status reports `DEGRADED: Visual scene degraded: LOW_LIGHT`
- **Cause**: Ambient illumination dropped below `min_brightness` (30.0).
- **Behavior**:
  - System logs a warning and flags the scene as degraded rather than falsely claiming normal surveillance.
  - CLAHE contrast enhancement and bilateral denoising are automatically engaged on inference frames.
- **Remedies**:
  - For total darkness (0 lux), visible-light sensors cannot extract information that does not exist. Connect an external 850nm/940nm IR illuminator or use a thermal camera (e.g. SIYI ZT30).

### Symptom: False Alarms from Moving Trees / Clouds
- **Remedies**:
  1. Define an exclusion zone in `config/config.yaml` over the tree canopy:
     ```yaml
     zones:
       list:
         - name: "exclusion_trees"
           is_exclusion_mask: true
           polygon: [[0.7, 0.0], [1.0, 0.0], [1.0, 0.4], [0.7, 0.4]]
     ```
  2. Ensure `motion.vegetation_noise_filter` and `motion.detect_shadows` are set to `true`.

---

## 5. Storage & Database Management

### Symptom: Storage Critical Alert
- **Cause**: Disk space dropped below `min_free_space_mb` (2048 MB).
- **Remedies**:
  - The retention manager automatically initiates emergency pruning of the oldest events.
  - Adjust retention policy in `config/config.yaml`:
    ```yaml
    events:
      retention_days: 7
      record_video_clips: false # Still-image-only mode saves 90% disk space
    ```
