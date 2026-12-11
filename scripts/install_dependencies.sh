#!/usr/bin/env bash
# Setup environment for Raspberry Pi 5 (CSI libcamera + RP1 GPIO + NCNN/YOLO) or Linux Workstation.
# Preserves device-specific Jetson installations when /etc/nv_tegra_release is present.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="${INTRUSION_PYTHON:-python3}"

if [ -f /etc/nv_tegra_release ]; then
    echo 'Jetson requires a separately validated NVIDIA Python/CUDA/OpenCV environment. See README.md; automatic replacement of device packages is disabled.' >&2
    exit 1
fi

"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required; Python 3.11+ recommended"'

IS_RPI=false
if [ -f /proc/device-tree/model ] && grep -qi "raspberry pi" /proc/device-tree/model 2>/dev/null; then
    IS_RPI=true
fi

if [ "$IS_RPI" = true ]; then
    echo "[*] Raspberry Pi detected: checking system CSI camera (libcamera/picamera2) & Pi 5 GPIO packages..."
    APT_PKGS=()
    for pkg in python3-picamera2 python3-libcamera python3-rpi-lgpio python3-lgpio rpicam-apps; do
        if ! dpkg -s "$pkg" >/dev/null 2>&1; then
            APT_PKGS+=("$pkg")
        fi
    done
    if [ "${#APT_PKGS[@]}" -gt 0 ] && command -v apt-get >/dev/null 2>&1; then
        echo "[*] Installing Raspberry Pi OS system packages: ${APT_PKGS[*]}"
        if [ "$EUID" -eq 0 ]; then
            apt-get update && apt-get install -y "${APT_PKGS[@]}" || true
        elif command -v sudo >/dev/null 2>&1; then
            sudo apt-get update && sudo apt-get install -y "${APT_PKGS[@]}" || true
        else
            echo "[!] Please install manually: sudo apt-get install -y ${APT_PKGS[*]}"
        fi
    fi
fi

# Use --system-site-packages so system-compiled picamera2 / libcamera / rpi-lgpio remain accessible inside .venv
if [ ! -d "$REPO_ROOT/.venv" ]; then
    echo "[*] Creating virtual environment with --system-site-packages at $REPO_ROOT/.venv..."
    "$PYTHON_BIN" -m venv --system-site-packages "$REPO_ROOT/.venv"
fi

VENV_PY="$REPO_ROOT/.venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

# Preserve system numpy 1.x ABI on Raspberry Pi OS Bookworm so picamera2/simplejpeg do not break
NUMPY_CONSTRAINT=""
if [ "$IS_RPI" = true ]; then
    SYS_NP_MAJ="$("$PYTHON_BIN" -c 'import numpy; print(numpy.__version__.split(".")[0])' 2>/dev/null || echo "")"
    if [ "$SYS_NP_MAJ" = "1" ]; then
        NUMPY_CONSTRAINT="numpy<2.0"
        echo "[*] System python3-numpy is 1.x; pinning $NUMPY_CONSTRAINT for picamera2/simplejpeg compatibility."
    fi
fi

# Install CPU-only PyTorch wheels on Raspberry Pi so PyPI CUDA/NVPL wheels (ARMv8.1+ LSE atomics) do not crash on Pi 4 Cortex-A72
if [ "$IS_RPI" = true ]; then
    echo "[*] Installing CPU-only PyTorch/torchvision wheels for Raspberry Pi..."
    "$VENV_PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision || true
fi

if [ -n "$NUMPY_CONSTRAINT" ]; then
    "$VENV_PY" -m pip install "$NUMPY_CONSTRAINT" -r "$REPO_ROOT/requirements.txt"
else
    "$VENV_PY" -m pip install -r "$REPO_ROOT/requirements.txt"
fi

# Install Pi 5 accelerated CPU inference runtimes (non-fatal if offline)
if [ "$IS_RPI" = true ]; then
    echo "[*] Installing Pi 5 runtime accelerators (ncnn, onnxruntime, rpi-lgpio)..."
    "$VENV_PY" -m pip install ncnn onnxruntime || echo "[!] Optional ncnn/onnxruntime install skipped; PyTorch CPU remains available."
    if ! "$VENV_PY" -c "import RPi.GPIO" >/dev/null 2>&1; then
        "$VENV_PY" -m pip install rpi-lgpio || true
    fi
    if [ -f "$REPO_ROOT/yolo11n.pt" ] && [ ! -d "$REPO_ROOT/yolo11n_ncnn_model" ]; then
        if "$VENV_PY" -c "import ncnn" >/dev/null 2>&1; then
            echo "[*] Exporting yolo11n.pt -> yolo11n_ncnn_model for fast Raspberry Pi 5 inference..."
            "$VENV_PY" "$REPO_ROOT/scripts/export_pi5_model.py" --model "$REPO_ROOT/yolo11n.pt" --format ncnn --imgsz 416 || true
        fi
    fi
fi

echo ""
echo "[+] Environment ready: $VENV_PY"
if [ "$IS_RPI" = true ]; then
    "$VENV_PY" -c '
for mod in ("cv2", "ultralytics", "yaml", "picamera2"):
    try:
        __import__(mod)
        print(f"    [OK] {mod}")
    except Exception as e:
        print(f"    [WARN] {mod}: {e}")
'
fi
