#!/usr/bin/env bash
# Start all model servers in the background.
# Each server loads its model once and stays running.
# Ctrl+C (or SIGTERM to this script) cleanly stops every child.
#
# Default GPU layout:
#   GPU 0 : molmopoint (:8765) + sam2 (:8767)
#   GPU 1 : sam-audio (:8766)
#   GPU 2 : pipeline.py subprocesses (see pipeline.py `GPU` constant)
#
# Usage:
#     bash start_servers.sh
#     GPU=4 SAM_AUDIO_GPU=5 bash start_servers.sh   # override
#     USE_SAM_AUDIO=0 bash start_servers.sh         # skip sam-audio
#     SAM2_MAX_CONCURRENT_REQUESTS=3 bash start_servers.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
USE_SAM_AUDIO="${USE_SAM_AUDIO:-0}"
GPU="${GPU:-1}"
SAM_AUDIO_GPU="${SAM_AUDIO_GPU:-2}"
SAM2_MAX_CONCURRENT_REQUESTS="${SAM2_MAX_CONCURRENT_REQUESTS:-5}"

# Resolve env python binaries directly. Using `conda run` creates an extra
# subprocess layer whose grandchildren escape the parent's process group,
# which makes signal-based cleanup unreliable. Direct invocation gives us
# bash → python, and PID management is trivial.
#
# Let CONDA_ENVS_DIRS (set by /home/env-home.sh) pick the right envs; fall
# back to the user's miniconda install when unset.
envs_root="${CONDA_ENVS_DIRS%%:*}"
: "${envs_root:=$HOME/miniconda3/envs}"
MOLMO_PY="$envs_root/molmopoint_v100/bin/python"
SAM2_PY="$envs_root/grounded_sam2/bin/python"
SAM_AUDIO_PY="$envs_root/sam-audio-v100/bin/python"

required_pys=("$MOLMO_PY" "$SAM2_PY")
if [ "$USE_SAM_AUDIO" = "1" ]; then
    required_pys+=("$SAM_AUDIO_PY")
fi
for py in "${required_pys[@]}"; do
    [ -x "$py" ] || { echo "[servers] missing env python: $py" >&2; exit 1; }
done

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

echo "[servers] starting molmopoint on :8765 (GPU $GPU) ..."
CUDA_VISIBLE_DEVICES="$GPU" "$MOLMO_PY" "$SCRIPT_DIR/molmopoint_server.py" &
PIDS+=($!)

echo "[servers] starting sam2 on :8767 (GPU $GPU, max concurrent requests $SAM2_MAX_CONCURRENT_REQUESTS) ..."
SAM2_MAX_CONCURRENT_REQUESTS="$SAM2_MAX_CONCURRENT_REQUESTS" CUDA_VISIBLE_DEVICES="$GPU" "$SAM2_PY" "$SCRIPT_DIR/sam2_server.py" &
PIDS+=($!)

ports_to_wait=(8765 8767)

if [ "$USE_SAM_AUDIO" = "1" ]; then
    echo "[servers] starting sam-audio on :8766 (GPU $SAM_AUDIO_GPU) ..."
    CUDA_VISIBLE_DEVICES="$SAM_AUDIO_GPU" "$SAM_AUDIO_PY" "$SCRIPT_DIR/sam_audio_server.py" &
    PIDS+=($!)
    ports_to_wait+=(8766)
    echo "[servers] PIDs: molmopoint=${PIDS[0]}, sam2=${PIDS[1]}, sam-audio=${PIDS[2]}"
else
    echo "[servers] USE_SAM_AUDIO=0 — skipping sam-audio (pipeline will use full video audio)"
    echo "[servers] PIDs: molmopoint=${PIDS[0]}, sam2=${PIDS[1]}"
fi

echo "[servers] waiting for all servers to be ready ..."
for port in "${ports_to_wait[@]}"; do
    while ! ss -ltn 2>/dev/null | grep -q "127.0.0.1:$port"; do
        sleep 2
    done
    echo "[servers] port $port ready"
done

echo "[servers] all servers ready. Press Ctrl+C to stop all."
wait
