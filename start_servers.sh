#!/usr/bin/env bash
# Start all model servers in the background.
# Each server loads its model once and stays running.
# Ctrl+C (or SIGTERM to this script) cleanly stops every child.
# Usage: bash start_servers.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Resolve env python binaries directly. Using `conda run` creates an extra
# subprocess layer whose grandchildren escape the parent's process group,
# which makes signal-based cleanup unreliable. Direct invocation gives us
# bash → python, and PID management is trivial.
#
# Resolve the conda envs directory, in order:
#   1. $ENVS_ROOT override
#   2. first entry of $CONDA_ENVS_DIRS
#   3. the envs dir of the active conda install ($CONDA_PREFIX)
#   4. /home/envs fallback
envs_root="${ENVS_ROOT:-${CONDA_ENVS_DIRS%%:*}}"
if [ -z "$envs_root" ] && [ -n "$CONDA_PREFIX" ]; then
    if [ "$(basename "$(dirname "$CONDA_PREFIX")")" = "envs" ]; then
        envs_root="$(dirname "$CONDA_PREFIX")"     # inside .../envs/<name>
    elif [ -d "$CONDA_PREFIX/envs" ]; then
        envs_root="$CONDA_PREFIX/envs"             # base install
    fi
fi
: "${envs_root:=/home/envs}"
MOLMO_PY="$envs_root/molmopoint/bin/python"
SAM2_PY="$envs_root/sam2/bin/python"
for py in "$MOLMO_PY" "$SAM2_PY"; do
    [ -x "$py" ] || { echo "[servers] missing env python: $py" >&2; exit 1; }
done
# NOTE: sam-audio is intentionally not started here. The pipeline launches it
# on demand (after molmopoint has been shut down), so only one of
# {molmopoint, sam-audio} is loaded at any time.

PIDS=()
cleanup() {
    trap - INT TERM EXIT
    echo ""
    echo "[servers] shutting down ..."
    for pid in "${PIDS[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    for _ in 1 2 3 4 5; do
        sleep 1
        still=0
        for pid in "${PIDS[@]}"; do
            kill -0 "$pid" 2>/dev/null && still=1
        done
        [ $still -eq 0 ] && break
    done
    for pid in "${PIDS[@]}"; do
        kill -KILL "$pid" 2>/dev/null || true
    done
    # Belt-and-suspenders: nuke any leftover server script by name.
    pkill -KILL -f "$SCRIPT_DIR/molmopoint_server.py" 2>/dev/null || true
    pkill -KILL -f "$SCRIPT_DIR/sam2_server.py" 2>/dev/null || true
    pkill -KILL -f "$SCRIPT_DIR/sam_audio_server.py" 2>/dev/null || true
    echo "[servers] stopped"
    exit 0
}
trap cleanup INT TERM EXIT

echo "[servers] starting molmopoint on :8765 ..."
"$MOLMO_PY" "$SCRIPT_DIR/molmopoint_server.py" &
PIDS+=($!)

echo "[servers] starting sam2 on :8767 ..."
"$SAM2_PY" "$SCRIPT_DIR/sam2_server.py" &
PIDS+=($!)

echo "[servers] PIDs: molmopoint=${PIDS[0]}, sam2=${PIDS[1]}"
echo "[servers] waiting for all servers to be ready ..."

for port in 8765 8767; do
    while ! ss -ltn 2>/dev/null | grep -q "127.0.0.1:$port"; do
        sleep 2
    done
    echo "[servers] port $port ready"
done

echo "[servers] all servers ready. Press Ctrl+C to stop all."
wait
