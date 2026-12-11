#!/usr/bin/env bash
# Installs and enables the systemd service for unattended 24/7 surveillance operation
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SERVICE_SRC="$REPO_ROOT/systemd/intrusion-detection.service"
SERVICE_DEST="/etc/systemd/system/intrusion-detection.service"

CURRENT_USER="${SUDO_USER:-$(id -un)}"
CURRENT_GROUP="$(id -gn "$CURRENT_USER")"
PYTHON_BIN="$REPO_ROOT/.venv/bin/python"

echo "============================================================"
echo " INSTALLING INTRUSION DETECTION SYSTEMD SERVICE"
echo " User: $CURRENT_USER | Group: $CURRENT_GROUP"
echo " Repo: $REPO_ROOT"
echo " Python: $PYTHON_BIN"
echo "============================================================"

# Prepare customized service file
TMP_SERVICE="$(mktemp /tmp/intrusion-detection.XXXXXX.service)"
trap 'rm -f "$TMP_SERVICE"' EXIT
CAMERA_FLAG="--siyi"
for arg in "$@"; do
    case "$arg" in
        --pi|--live-pi) CAMERA_FLAG="--pi" ;;
        --siyi|--live-siyi) CAMERA_FLAG="--siyi" ;;
    esac
done

cat "$SERVICE_SRC" | \
    sed "s|^User=.*|User=$CURRENT_USER|" | \
    sed "s|^Group=.*|Group=$CURRENT_GROUP|" | \
    sed "s|^WorkingDirectory=.*|WorkingDirectory=$REPO_ROOT|" | \
    sed "s|^ExecStart=.*|ExecStart=$REPO_ROOT/run $CAMERA_FLAG --no-gui|" > "$TMP_SERVICE"

if [ "$EUID" -ne 0 ]; then
    echo "Elevating privileges with sudo to install into /etc/systemd/system..."
    sudo cp "$TMP_SERVICE" "$SERVICE_DEST"
    sudo chmod 644 "$SERVICE_DEST"
    sudo systemctl daemon-reload
    echo "Enabling service to start on boot..."
    sudo systemctl enable intrusion-detection.service
else
    cp "$TMP_SERVICE" "$SERVICE_DEST"
    chmod 644 "$SERVICE_DEST"
    systemctl daemon-reload
    systemctl enable intrusion-detection.service
fi

rm -f "$TMP_SERVICE"

echo ""
echo "============================================================"
echo " Service successfully installed and enabled!"
echo " Useful commands:"
echo "   Start service:   sudo systemctl start intrusion-detection"
echo "   Stop service:    sudo systemctl stop intrusion-detection"
echo "   Restart service: sudo systemctl restart intrusion-detection"
echo "   Service status:  sudo systemctl status intrusion-detection"
echo "   Live logs:       journalctl -u intrusion-detection -f"
echo "============================================================"
