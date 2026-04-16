#!/usr/bin/env python3
"""SAM-Audio inference server.

Loads the model once and serves POST /separate with JSON body:
{
    "video_path": <abs path to .mp4>,
    "mask_path":  <abs path to .npy, bool tensor [N, 1, H, W], or "" for no mask>,
    "description": <str, optional text prompt>,
    "output_dir":  <abs path, where to write .wav files>
}

Returns:
{
    "target_path":   <abs path to separated target .wav>,
    "residual_path": <abs path to separated residual .wav>,
    "sample_rate":   48000
}

Run with the `sam-audio` conda env active. Stays running; client hits
http://127.0.0.1:8766/separate.
"""

import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torchcodec.decoders import VideoDecoder

from sam_audio import SAMAudio, SAMAudioProcessor

CHECKPOINT = os.environ.get("SAM_AUDIO_MODEL", "facebook/sam-audio-large")
HOST = "127.0.0.1"
PORT = 8766


def log(msg):
    print(f"[sam-audio] {msg}", flush=True)


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    log(f"loading model from {CHECKPOINT} ...")
    model = SAMAudio.from_pretrained(CHECKPOINT).to(device).eval()
    log(f"model loaded in {time.time() - t0:.1f}s")

    t1 = time.time()
    log("loading processor ...")
    processor = SAMAudioProcessor.from_pretrained(CHECKPOINT)
    log(f"processor loaded in {time.time() - t1:.1f}s")

    log(f"total load time: {time.time() - t0:.1f}s, device: {device}")
    return model, processor, device


def separate(model, processor, device, video_path, mask_path, description, output_dir):
    log(f"request: video={video_path}, mask={mask_path or '(none)'}, desc='{description}'")

    # Load video frames: (N, C, H, W)
    t0 = time.time()
    log("decoding video ...")
    decoder = VideoDecoder(video_path)
    frames = decoder[:]
    log(f"video decoded: {frames.shape}, {time.time() - t0:.1f}s")

    # Load mask: bool array [N, 1, H, W]. Empty path = no mask = keep entire video.
    if mask_path:
        if mask_path.endswith(".npz"):
            mask = torch.from_numpy(np.load(mask_path)["mask"])
        else:
            mask = torch.from_numpy(np.load(mask_path))
        log(f"mask loaded from {mask_path}, shape={mask.shape}")
    else:
        n, _, h, w = frames.shape
        mask = torch.zeros(n, 1, h, w, dtype=torch.bool)
        log(f"no mask provided, using full video ({n} frames)")

    # Apply mask to video
    log("applying mask & building inputs ...")
    masked_videos = processor.mask_videos([frames], [mask])

    # Build inputs
    inputs = processor(
        audios=[video_path],
        descriptions=[description or ""],
        masked_videos=masked_videos,
    ).to(device)
    log("inputs ready, running separation ...")

    # Inference
    t1 = time.time()
    with torch.inference_mode():
        result = model.separate(inputs)
    log(f"separation done in {time.time() - t1:.1f}s")

    # Save outputs
    sample_rate = processor.audio_sampling_rate
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    stem = Path(video_path).stem
    target_path = str(out / f"{stem}_target.wav")
    residual_path = str(out / f"{stem}_residual.wav")

    torchaudio.save(target_path, result.target[0].cpu().unsqueeze(0), sample_rate)
    torchaudio.save(residual_path, result.residual[0].cpu().unsqueeze(0), sample_rate)
    log(f"saved: {target_path}, {residual_path} (total {time.time() - t0:.1f}s)")

    return target_path, residual_path, sample_rate


class Handler(BaseHTTPRequestHandler):
    model = None
    processor = None
    device = None

    def do_POST(self):
        if self.path != "/separate":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        try:
            target_path, residual_path, sr = separate(
                self.model, self.processor, self.device,
                body["video_path"],
                body.get("mask_path", ""),
                body.get("description", ""),
                body["output_dir"],
            )
            resp = json.dumps({
                "target_path": target_path,
                "residual_path": residual_path,
                "sample_rate": sr,
            }).encode()
            self.send_response(200)
        except Exception as e:
            log(f"error: {e}")
            resp = json.dumps({"error": str(e)}).encode()
            self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, fmt, *args):
        print(f"[sam-audio] {fmt % args}", flush=True)


def main():
    log(f"checkpoint: {CHECKPOINT}")
    log(f"CUDA available: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0)}")
    Handler.model, Handler.processor, Handler.device = load_model()
    log(f"ready on http://{HOST}:{PORT}")
    HTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""
How to run:

Terminal 1 (start server, keep it running):
    conda activate sam-audio
    python /workspace/force-aware-video-generation/sam_audio_server.py

Wait for: [sam-audio] ready on http://127.0.0.1:8766

Terminal 2 (client):
    python /workspace/force-aware-video-generation/sam_audio_client.py \
        /path/to/video.mp4 \
        /path/to/mask.npy \
        --description "the person speaking" \
        --output-dir /path/to/output/

mask.npy should be a bool numpy array of shape [N, 1, H, W] where N = number of frames.
mask=True means "mask out this region", mask=False means "keep this region".
"""
