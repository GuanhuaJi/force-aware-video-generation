#!/usr/bin/env python3
"""MolmoPoint inference server.

Loads the model once and serves POST /infer with JSON body
{"image_path": <abs path>, "prompt": <str>}. Returns
{"points": [[x, y], ...], "generated_text": <str>}.

Run with the `molmopoint` conda env active. Stays running; client hits
http://127.0.0.1:8765/infer.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor

transformers.logging.set_verbosity_info()

CHECKPOINT = os.environ.get("MOLMOPOINT_MODEL", "allenai/MolmoPoint-8B")
HOST = "127.0.0.1"
PORT = 8765


def log(msg):
    print(f"[server] {msg}", flush=True)


def load_model():
    t0 = time.time()
    log(f"loading model weights from {CHECKPOINT} in bf16 (~16GB) ...")
    # bf16 matches the checkpoint's native precision and has fp32 dynamic
    # range. Molmo's custom head writes large-negative mask values into the
    # logits tensor, which overflow fp16 (max ~65504) — so bf16 is required
    # for correctness. On V100 (no bf16 tensor cores) bf16 ops run via
    # software emulation; slower than fp16 but works and uses ~16GB.
    model = AutoModelForImageTextToText.from_pretrained(
        CHECKPOINT, trust_remote_code=True, dtype=torch.bfloat16,
        device_map="cuda", local_files_only=True,
    )
    log(f"model loaded in {time.time() - t0:.1f}s")

    t1 = time.time()
    log("loading processor / tokenizer ...")
    processor = AutoProcessor.from_pretrained(
        CHECKPOINT, trust_remote_code=True, padding_side="left",
        local_files_only=True,
    )
    log(f"processor loaded in {time.time() - t1:.1f}s")
    log(f"total load time: {time.time() - t0:.1f}s")
    return model, processor


def infer(model, processor, image_path, prompt):
    messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image", "image": image_path},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True, padding=True,
        return_pointing_metadata=True,
    )
    metadata = inputs.pop("metadata")
    inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(
            **inputs,
            logits_processor=model.build_logit_processor_from_inputs(inputs),
            max_new_tokens=200,
        )

    generated_tokens = output[:, inputs["input_ids"].size(1):]
    generated_text = processor.post_process_image_text_to_text(
        generated_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False,
    )[0]
    points = model.extract_image_points(
        generated_text,
        metadata["token_pooling"],
        metadata["subpatch_mapping"],
        metadata["image_sizes"],
    )
    return np.array(points).tolist(), generated_text


class Handler(BaseHTTPRequestHandler):
    model = None
    processor = None

    def do_POST(self):
        if self.path == "/shutdown":
            resp = b'{"status":"shutting down"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)
            self.wfile.flush()
            # Exit from a background thread so this handler returns cleanly.
            import os, threading
            log("received /shutdown — exiting")
            threading.Thread(
                target=lambda: (time.sleep(0.3), os._exit(0)), daemon=True,
            ).start()
            return
        if self.path != "/infer":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))
        try:
            points, text = infer(self.model, self.processor,
                                 body["image_path"], body["prompt"])
            resp = json.dumps({"points": points, "generated_text": text}).encode()
            self.send_response(200)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            log(f"inference error: {e}\n{tb}")
            resp = json.dumps({"error": str(e), "traceback": tb}).encode()
            self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, fmt, *args):
        print(f"[server] {fmt % args}")


def main():
    log(f"checkpoint: {CHECKPOINT}")
    log(f"CUDA available: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0)}")
    Handler.model, Handler.processor = load_model()
    log(f"ready on http://{HOST}:{PORT}")
    HTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""
How to run:

Terminal 1 (start server, keep it running):
    conda activate molmopoint
    python /workspace/force-aware-video-generation/molmopoint_server.py

First load takes ~1-2 min (33GB model from persistent storage).
Wait for: [server] ready on http://127.0.0.1:8765

Terminal 2 (client, run as many times as you want):
    python /workspace/force-aware-video-generation/molmopoint_client.py \
        /workspace/force-aware-video-generation/capture_20260413_205802/april_tag_image.png "point to april tag"

Output: <image_stem>_molmopoint.png (overlay with marked points)
Override output path with --output /path/to/out.png
"""
