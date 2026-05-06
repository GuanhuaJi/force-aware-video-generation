#!/usr/bin/env python3
"""SAM2 video segmentation server.

Loads the model once and serves POST /segment with JSON body:
{
    "video_path": <abs path to .mp4>,
    "points":     [[x, y], ...],       (optional, point prompts)
    "labels":     [1, ...],          (1=foreground, 0=background; default all 1)
    "box":        [x1, y1, x2, y2],  (optional, box prompt)
    "frame_idx":  0,                 (which frame the prompts are on; default 0)
    "output_path": <abs path to save mask .npy>
}

Returns:
{
    "mask_path":  <abs path to .npy, bool [N, 1, H, W]>,
    "num_frames": N,
    "height":     H,
    "width":      W
}

Run with the `sam2` conda env active. Stays running; client hits
http://127.0.0.1:8767/segment.
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

REPO_DIR = Path(__file__).resolve().parent
SAM2_DIR = REPO_DIR / "third_party" / "sam2"
# The sam2 package isn't pip-installed; expose it via sys.path so
# `import sam2.build_sam` resolves to third_party/sam2/sam2/.
sys.path.insert(0, str(SAM2_DIR))

from hydra.core.global_hydra import GlobalHydra
from hydra import initialize_config_dir
from sam2.build_sam import build_sam2_video_predictor

# Default to SAM 2.1 checkpoint+config shipped in Grounded-SAM-2
# (the 2.0 files are not present in this checkout).
CHECKPOINT = os.environ.get(
    "SAM2_CHECKPOINT", str(SAM2_DIR / "checkpoints" / "sam2.1_hiera_large.pt")
)
MODEL_CFG = os.environ.get("SAM2_MODEL_CFG", "sam2.1/sam2.1_hiera_l.yaml")
SAM2_CONFIG_DIR = str(SAM2_DIR / "sam2" / "configs")
HOST = "127.0.0.1"
PORT = 8767
MAX_CONCURRENT_REQUESTS = int(os.environ.get("SAM2_MAX_CONCURRENT_REQUESTS", 5))


def log(msg):
    print(f"[sam2] {msg}", flush=True)


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    log(f"loading checkpoint: {CHECKPOINT}")
    log(f"model config: {MODEL_CFG}")
    log(f"config dir: {SAM2_CONFIG_DIR}")
    # Initialize hydra with the correct config directory
    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=SAM2_CONFIG_DIR, version_base="1.2")
    predictor = build_sam2_video_predictor(MODEL_CFG, CHECKPOINT, device=device)
    log(f"model loaded in {time.time() - t0:.1f}s, device: {device}")
    return predictor, device


def segment_video(predictor, device, video_path, points, labels, frame_idx, output_path, box=None):
    log(f"request: video={video_path}, points={points}, box={box}, frame={frame_idx}")

    t0 = time.time()
    log("initializing video session ...")
    inference_state = predictor.init_state(video_path=video_path)
    log(f"video loaded in {time.time() - t0:.1f}s")

    # Add prompt (points, box, or both)
    kwargs = dict(
        inference_state=inference_state,
        frame_idx=frame_idx,
        obj_id=1,
        normalize_coords=True,
    )
    if points:
        kwargs["points"] = np.array(points, dtype=np.float32)
        kwargs["labels"] = np.array(labels, dtype=np.int32)
        log(f"adding {len(points)} point(s) on frame {frame_idx}")
    if box:
        kwargs["box"] = np.array(box, dtype=np.float32)
        log(f"adding box {box} on frame {frame_idx}")

    _, _, out_mask_logits = predictor.add_new_points_or_box(**kwargs)
    log(f"initial mask on frame {frame_idx}: {out_mask_logits.shape}")

    # Propagate through all frames
    log("propagating masks through video ...")
    t1 = time.time()
    masks = {}
    for fid, obj_ids, video_res_masks in predictor.propagate_in_video(inference_state):
        masks[fid] = (video_res_masks[0] > 0.0).cpu().numpy()  # [1, H, W] bool

    log(f"propagation done in {time.time() - t1:.1f}s, {len(masks)} frames")

    # Stack into [N, 1, H, W] sorted by frame index
    num_frames = max(masks.keys()) + 1
    mask_list = [masks[i] for i in range(num_frames)]
    mask_array = np.stack(mask_list, axis=0)  # [N, 1, H, W]
    log(f"mask shape: {mask_array.shape}")

    # Save compressed npz
    np.savez_compressed(output_path, mask=mask_array)
    file_mb = os.path.getsize(output_path) / 1024 / 1024
    log(f"saved mask -> {output_path} ({file_mb:.1f}MB)")

    # Determine overlay directory (sibling of mask directory)
    mask_dir = Path(output_path).parent
    overlay_dir = mask_dir.parent / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(output_path).stem  # e.g. "object_a"

    # Save mp4 visualization (white mask on black background, as RGB)
    mp4_path = str(overlay_dir / f"{stem}_mask.mp4")
    mask_vis = (mask_array[:, 0] * 255).astype(np.uint8)  # [N, H, W], 0 or 255
    mask_rgb = np.stack([mask_vis, mask_vis, mask_vis], axis=-1)  # [N, H, W, 3]
    iio.imwrite(mp4_path, mask_rgb, fps=30, codec="libx264", plugin="pyav")
    log(f"saved mask video -> {mp4_path}")

    # Save overlay mp4 (colored mask on original video)
    overlay_mp4 = str(overlay_dir / f"{stem}_overlay.mp4")
    frames = iio.imread(video_path, plugin="pyav")  # [N, H, W, 3] uint8
    color = np.array([255, 64, 64], dtype=np.uint8)  # red tint
    alpha = 0.4
    overlay_frames = []
    for i in range(min(len(frames), num_frames)):
        frame = frames[i].copy()
        m = mask_array[i, 0]  # [H, W] bool
        frame[m] = (frame[m] * (1 - alpha) + color * alpha).astype(np.uint8)
        overlay_frames.append(frame)
    iio.imwrite(overlay_mp4, np.stack(overlay_frames), fps=30, codec="libx264", plugin="pyav")
    log(f"saved overlay video -> {overlay_mp4}")

    log(f"total {time.time() - t0:.1f}s")

    # Reset state for next request
    predictor.reset_state(inference_state)

    return output_path, mask_array.shape


class Handler(BaseHTTPRequestHandler):
    predictor = None
    device = None
    request_slots = threading.BoundedSemaphore(MAX_CONCURRENT_REQUESTS)
    active_lock = threading.Lock()
    active_requests = 0

    def do_POST(self):
        if self.path != "/segment":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        log(f"waiting for SAM2 request slot ({MAX_CONCURRENT_REQUESTS} max) ...")
        self.request_slots.acquire()
        with self.active_lock:
            type(self).active_requests += 1
            active = type(self).active_requests
        log(f"accepted request ({active}/{MAX_CONCURRENT_REQUESTS} active)")
        try:
            points = body.get("points", None)
            labels = body.get("labels", [1] * len(points)) if points else None
            box = body.get("box", None)
            frame_idx = body.get("frame_idx", 0)
            mask_path, shape = segment_video(
                self.predictor, self.device,
                body["video_path"],
                points, labels, frame_idx,
                body["output_path"],
                box=box,
            )
            resp = json.dumps({
                "mask_path": mask_path,
                "num_frames": shape[0],
                "height": shape[2],
                "width": shape[3],
            }).encode()
            self.send_response(200)
        except Exception as e:
            log(f"error: {e}")
            import traceback
            traceback.print_exc()
            resp = json.dumps({"error": str(e)}).encode()
            self.send_response(500)
        finally:
            with self.active_lock:
                type(self).active_requests -= 1
                active = type(self).active_requests
            self.request_slots.release()
            log(f"released request slot ({active}/{MAX_CONCURRENT_REQUESTS} active)")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, fmt, *args):
        print(f"[sam2] {fmt % args}", flush=True)


def main():
    log(f"checkpoint: {CHECKPOINT}")
    log(f"CUDA available: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0)}")
    log(f"max concurrent requests: {MAX_CONCURRENT_REQUESTS}")
    Handler.predictor, Handler.device = load_model()
    log(f"ready on http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""
How to run:

Terminal 1 (start server, keep it running):
    conda activate sam2
    python /workspace/force-aware-video-generation/sam2_server.py

Wait for: [sam2] ready on http://127.0.0.1:8767

Terminal 2 (via pipeline or directly):
    python /workspace/force-aware-video-generation/pipeline.py \
        /workspace/force-aware-video-generation/capture_20260413_205802 \
        --object-a "yellow peeler" \
        --object-b "white radish"

The server takes a video + point prompt, propagates SAM2 masks through
all frames, and saves the result as a .npy file (bool, [N, 1, H, W]).
"""
