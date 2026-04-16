#!/usr/bin/env bash
# Start all model servers in the background.
# Each server loads its model once and stays running.
# Usage: bash start_servers.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "[servers] starting molmopoint on :8765 ..."
conda run --no-banner -n molmopoint \
    python "$SCRIPT_DIR/molmopoint_server.py" &
PID_MOLMO=$!

echo "[servers] starting sam-audio on :8766 ..."
conda run --no-banner -n sam-audio \
    python "$SCRIPT_DIR/sam_audio_server.py" &
PID_SAM=$!

echo "[servers] starting sam2 on :8767 ..."
conda run --no-banner -n sam2 \
    python "$SCRIPT_DIR/sam2_server.py" &
PID_SAM2=$!

echo "[servers] PIDs: molmopoint=$PID_MOLMO, sam-audio=$PID_SAM, sam2=$PID_SAM2"
echo "[servers] waiting for all servers to be ready ..."

# Wait for ports to open
for port in 8765 8766 8767; do
    while ! ss -ltn 2>/dev/null | grep -q "127.0.0.1:$port"; do
        sleep 2
    done
    echo "[servers] port $port ready"
done

echo "[servers] all servers ready. Press Ctrl+C to stop all."
wait
