#!/usr/bin/env bash
# Install and enable the axle-counter systemd service on Raspberry Pi / Linux.
# Usage: bash deploy/install_service.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${SUDO_USER:-$(whoami)}"
UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"

if [ ! -x "$UV_BIN" ]; then
  echo "Error: uv not found at $UV_BIN. Install uv first: https://docs.astral.sh/uv/" >&2
  exit 1
fi

TMP_UNIT="$(mktemp)"
sed \
  -e "s|^User=.*|User=${RUN_USER}|" \
  -e "s|^WorkingDirectory=.*|WorkingDirectory=${REPO_DIR}|" \
  -e "s|^ExecStart=.*|ExecStart=${UV_BIN} run axle-counter watch --config config.yaml --backend yolo|" \
  "${REPO_DIR}/deploy/axle-counter.service" > "$TMP_UNIT"

echo "Installing /etc/systemd/system/axle-counter.service (User=${RUN_USER}, Dir=${REPO_DIR})..."
sudo cp "$TMP_UNIT" /etc/systemd/system/axle-counter.service
rm -f "$TMP_UNIT"
sudo systemctl daemon-reload
sudo systemctl enable --now axle-counter.service
sudo systemctl status axle-counter.service --no-pager
