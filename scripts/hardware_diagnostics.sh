#!/usr/bin/env bash
# Hardware diagnostics script for NVIDIA Jetson and SIYI camera system
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DIAG_DIR="$REPO_ROOT/data/diagnostics"
mkdir -p "$DIAG_DIR"

TIMESTAMP="$(date -u +"%Y%m%d_%H%M%SZ")"
OUTPUT_FILE="$DIAG_DIR/hardware_diagnostics_$TIMESTAMP.txt"
JSON_FILE="$DIAG_DIR/hardware_diagnostics_$TIMESTAMP.json"

SIYI_IP="${1:-192.168.144.25}"
SIYI_RTSP_PORT="${2:-8554}"
SIYI_UDP_PORT="${3:-37260}"

echo "============================================================" | tee "$OUTPUT_FILE"
echo " JETSON + SIYI SURVEILLANCE HARDWARE & SYSTEM DIAGNOSTICS" | tee -a "$OUTPUT_FILE"
echo " Timestamp (UTC): $TIMESTAMP" | tee -a "$OUTPUT_FILE"
echo " Target SIYI IP: $SIYI_IP (RTSP: $SIYI_RTSP_PORT, UDP: $SIYI_UDP_PORT)" | tee -a "$OUTPUT_FILE"
echo "============================================================" | tee -a "$OUTPUT_FILE"

# 1. System and Platform Architecture
echo "" | tee -a "$OUTPUT_FILE"
echo "[1] System & Platform Architecture:" | tee -a "$OUTPUT_FILE"
OS_INFO=$(cat /etc/os-release | grep "PRETTY_NAME" | cut -d= -f2 | tr -d '"')
KERNEL=$(uname -r)
ARCH=$(uname -m)
echo "  OS:           $OS_INFO" | tee -a "$OUTPUT_FILE"
echo "  Kernel:       $KERNEL" | tee -a "$OUTPUT_FILE"
echo "  Architecture: $ARCH" | tee -a "$OUTPUT_FILE"

IS_JETSON=false
IS_RPI=false
JETSON_MODEL="Not Jetson (Standard $ARCH)"
L4T_VERSION="N/A"
HW_MODEL="Generic $ARCH"

if [ -f /proc/device-tree/model ]; then
    HW_MODEL=$(tr -d '\0' < /proc/device-tree/model)
fi

if [ -f /etc/nv_tegra_release ]; then
    IS_JETSON=true
    L4T_VERSION=$(head -n 1 /etc/nv_tegra_release)
    JETSON_MODEL="$HW_MODEL"
elif echo "$HW_MODEL" | grep -qi "raspberry pi"; then
    IS_RPI=true
fi
echo "  Is Jetson:    $IS_JETSON" | tee -a "$OUTPUT_FILE"
echo "  Is RPi:       $IS_RPI" | tee -a "$OUTPUT_FILE"
echo "  Model:        $HW_MODEL" | tee -a "$OUTPUT_FILE"
echo "  L4T Release:  $L4T_VERSION" | tee -a "$OUTPUT_FILE"

if [ "$IS_RPI" = true ]; then
    echo "" | tee -a "$OUTPUT_FILE"
    echo "[1b] Raspberry Pi CSI Cameras & Thermal:" | tee -a "$OUTPUT_FILE"
    if command -v vcgencmd >/dev/null 2>&1; then
        vcgencmd measure_temp 2>/dev/null | sed 's/^/  SoC Temp:     /' | tee -a "$OUTPUT_FILE" || true
    fi
    if command -v rpicam-hello >/dev/null 2>&1; then
        rpicam-hello --list-cameras 2>&1 | sed 's/^/  /' | tee -a "$OUTPUT_FILE" || true
    elif command -v libcamera-hello >/dev/null 2>&1; then
        libcamera-hello --list-cameras 2>&1 | sed 's/^/  /' | tee -a "$OUTPUT_FILE" || true
    else
        echo "  rpicam-hello / libcamera-hello not found" | tee -a "$OUTPUT_FILE"
    fi
fi

# 2. CPU & Memory Resources
echo "" | tee -a "$OUTPUT_FILE"
echo "[2] CPU & Memory Resources:" | tee -a "$OUTPUT_FILE"
CPU_CORES=$(nproc)
echo "  CPU Cores:    $CPU_CORES" | tee -a "$OUTPUT_FILE"
if command -v free >/dev/null 2>&1; then
    MEM_TOTAL=$(free -m | awk '/Mem:/ {print $2}')
    MEM_AVAIL=$(free -m | awk '/Mem:/ {print $7}')
    SWAP_TOTAL=$(free -m | awk '/Swap:/ {print $2}')
    echo "  Total RAM:    ${MEM_TOTAL} MB" | tee -a "$OUTPUT_FILE"
    echo "  Avail RAM:    ${MEM_AVAIL} MB" | tee -a "$OUTPUT_FILE"
    echo "  Total Swap:   ${SWAP_TOTAL} MB" | tee -a "$OUTPUT_FILE"
fi

# 3. Storage Availability
echo "" | tee -a "$OUTPUT_FILE"
echo "[3] Storage Availability:" | tee -a "$OUTPUT_FILE"
DISK_AVAIL_KB=$(df -k "$REPO_ROOT" | awk 'NR==2 {print $4}')
DISK_AVAIL_GB=$(awk "BEGIN {printf \"%.2f\", $DISK_AVAIL_KB / 1024 / 1024}")
DISK_USE_PCT=$(df -k "$REPO_ROOT" | awk 'NR==2 {print $5}')
echo "  Target Disk Avail: ${DISK_AVAIL_GB} GB (Used: $DISK_USE_PCT)" | tee -a "$OUTPUT_FILE"

# 4. CUDA, GPU & TensorRT
echo "" | tee -a "$OUTPUT_FILE"
echo "[4] CUDA, GPU & TensorRT Acceleration:" | tee -a "$OUTPUT_FILE"
CUDA_VERSION="Not Detected"
if command -v nvcc >/dev/null 2>&1; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //; s/,.*//')
elif [ -d /usr/local/cuda/bin ]; then
    if [ -x /usr/local/cuda/bin/nvcc ]; then
        CUDA_VERSION=$(/usr/local/cuda/bin/nvcc --version | grep "release" | sed 's/.*release //; s/,.*//')
    fi
fi
echo "  CUDA Toolkit: $CUDA_VERSION" | tee -a "$OUTPUT_FILE"

TRT_VERSION="Not Detected"
if dpkg -l 2>/dev/null | grep -iE "nvinfer|tensorrt" >/dev/null; then
    TRT_PKG=$(dpkg -l | grep -iE "libnvinfer[0-9]|tensorrt" | head -n 1 | awk '{print $2, $3}')
    TRT_VERSION="$TRT_PKG"
fi
echo "  TensorRT Dpkg:$TRT_VERSION" | tee -a "$OUTPUT_FILE"

if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "Unknown GPU")
    echo "  Discrete GPU: $GPU_NAME" | tee -a "$OUTPUT_FILE"
elif [ -f /sys/devices/soc0/family ]; then
    SOC_FAMILY=$(cat /sys/devices/soc0/family 2>/dev/null || echo "Tegra")
    echo "  Integrated GPU: Tegra ($SOC_FAMILY)" | tee -a "$OUTPUT_FILE"
fi

# 5. Python & Vision Frameworks
echo "" | tee -a "$OUTPUT_FILE"
echo "[5] Python & Vision Frameworks:" | tee -a "$OUTPUT_FILE"
PYTHON_BIN=""
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
fi

if [ -n "$PYTHON_BIN" ]; then
    echo "  Python Exec:  $PYTHON_BIN" | tee -a "$OUTPUT_FILE"
    $PYTHON_BIN - << 'EOF' | tee -a "$OUTPUT_FILE"
import sys
print(f"  Python Ver:   {sys.version.split()[0]}")

try:
    import cv2
    gstreamer_support = "GStreamer: YES" in cv2.getBuildInformation()
    print(f"  OpenCV Ver:   {cv2.__version__} (GStreamer: {gstreamer_support})")
except ImportError as e:
    print(f"  OpenCV:       Not installed ({e})")

try:
    import torch
    cuda_avail = torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    print(f"  PyTorch Ver:  {torch.__version__} (CUDA: {cuda_avail}, Device: {dev_name})")
except ImportError:
    print("  PyTorch:      Not installed (optional if using TensorRT/ONNX)")

try:
    import tensorrt as trt
    print(f"  TensorRT Py:  {trt.__version__}")
except ImportError:
    print("  TensorRT Py:  Not found in current Python path")

try:
    import yaml
    print(f"  PyYAML:       Available ({yaml.__version__})")
except ImportError:
    print("  PyYAML:       Not installed")

try:
    from picamera2 import Picamera2
    cams = Picamera2.global_camera_info()
    print(f"  Picamera2:    Available (CSI cameras detected: {len(cams)})")
except Exception as e:
    print(f"  Picamera2:    Unavailable ({e})")

try:
    import shutil, subprocess
    import hailo_platform as hp
    devs = list(hp.Device.scan())
    if devs:
        arch = "Unknown"
        fw = ""
        state_note = ""
        dev = hp.Device(devs[0])
        try:
            ctrl = dev.control
            ident = ctrl.identify()
            arch = str(ident.device_architecture)
            fw = f", fw={ident.firmware_version.major}.{ident.firmware_version.minor}.{ident.firmware_version.revision}"
        except Exception:
            if shutil.which("hailortcli"):
                cli = subprocess.run(["hailortcli", "fw-control", "identify"], capture_output=True, text=True, timeout=5)
                for line in cli.stdout.splitlines():
                    if "Device Architecture:" in line:
                        arch = line.split(":", 1)[1].strip()
                    elif "Firmware Version:" in line:
                        fw = ", fw=" + line.split(":", 1)[1].strip().split()[0]
        try:
            with hp.VDevice() as vd:
                _ = vd.get_physical_devices_ids()
            state_note = "ready"
        except Exception as ve:
            if "OUT_OF_PHYSICAL_DEVICES" in str(ve) or "74" in str(ve):
                state_note = "active in running pipeline"
            else:
                state_note = str(ve)
        print(f"  Hailo NPU:    Available ({arch}{fw}, devices={devs}, {state_note})")
    else:
        print("  Hailo NPU:    Unavailable (no physical Hailo devices detected)")
except Exception as e:
    print(f"  Hailo NPU:    Unavailable ({e})")

for mod in ("ncnn", "onnxruntime", "RPi.GPIO", "lgpio"):
    try:
        __import__(mod)
        print(f"  {mod+':':<14}Available")
    except Exception:
        print(f"  {mod+':':<14}Not installed")
EOF
else
    echo "  Python:       No suitable python3 found" | tee -a "$OUTPUT_FILE"
fi

# 6. Network & SIYI Camera Reachability
echo "" | tee -a "$OUTPUT_FILE"
echo "[6] Network & SIYI Camera Reachability:" | tee -a "$OUTPUT_FILE"
PING_OK=false
if ping -c 1 -W 2 "$SIYI_IP" >/dev/null 2>&1; then
    PING_OK=true
    echo "  Ping $SIYI_IP: REACHABLE" | tee -a "$OUTPUT_FILE"
else
    echo "  Ping $SIYI_IP: UNREACHABLE (Expected if camera is offline / mock mode)" | tee -a "$OUTPUT_FILE"
fi

RTSP_PORT_OK=false
if command -v nc >/dev/null 2>&1; then
    if nc -z -w 2 "$SIYI_IP" "$SIYI_RTSP_PORT" 2>/dev/null; then
        RTSP_PORT_OK=true
        echo "  RTSP Port $SIYI_RTSP_PORT: OPEN" | tee -a "$OUTPUT_FILE"
    else
        echo "  RTSP Port $SIYI_RTSP_PORT: CLOSED / UNREACHABLE" | tee -a "$OUTPUT_FILE"
    fi
fi

# SIYI UDP Probe via Python
if [ -n "$PYTHON_BIN" ]; then
    echo "  Probing SIYI UDP SDK (port $SIYI_UDP_PORT)..." | tee -a "$OUTPUT_FILE"
    $PYTHON_BIN - << EOF | tee -a "$OUTPUT_FILE"
import socket, struct, sys

def crc16_xmodem(data: bytes) -> int:
    crc = 0x0000
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc

# CMD 0x01: Acquire Firmware Version
cmd = 0x01
body = b"\x55\x66\x01\x00\x00\x00\x00" + bytes((cmd,))
packet = body + struct.pack("<H", crc16_xmodem(body))

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(1.5)
try:
    sock.sendto(packet, ("$SIYI_IP", int("$SIYI_UDP_PORT")))
    resp, addr = sock.recvfrom(1024)
    print(f"  SIYI UDP Probe: SUCCESS, response received ({len(resp)} bytes from {addr})")
except socket.timeout:
    print(f"  SIYI UDP Probe: TIMEOUT (No response from $SIYI_IP:$SIYI_UDP_PORT)")
except Exception as exc:
    print(f"  SIYI UDP Probe: Exception {exc}")
finally:
    sock.close()
EOF
fi

# Summary recommendation
echo "" | tee -a "$OUTPUT_FILE"
echo "============================================================" | tee -a "$OUTPUT_FILE"
echo " RECOMMENDATION / RUNTIME PROFILE:" | tee -a "$OUTPUT_FILE"
if [ "$IS_JETSON" = true ]; then
    echo " Target: Real Jetson ($JETSON_MODEL)" | tee -a "$OUTPUT_FILE"
    echo " Suggested Preset: See config/hardware_profiles.yaml for $JETSON_MODEL" | tee -a "$OUTPUT_FILE"
elif [ "$IS_RPI" = true ]; then
    echo " Target: Raspberry Pi ($HW_MODEL)" | tee -a "$OUTPUT_FILE"
    echo " Suggested Modes: ./run --siyi (SIYI A8 mini) or ./run --pi (CSI Camera, config/config_pi5.yaml)" | tee -a "$OUTPUT_FILE"
else
    echo " Target: Host/Development environment ($ARCH)" | tee -a "$OUTPUT_FILE"
    echo " Suggested Preset: 'development_host' or simulation with recorded video" | tee -a "$OUTPUT_FILE"
fi
echo " Report written to: $OUTPUT_FILE" | tee -a "$OUTPUT_FILE"
echo "============================================================" | tee -a "$OUTPUT_FILE"
