#!/usr/bin/env python3
"""SAM-Audio inference client.

Sends (video, mask, description) to the running sam_audio_server and gets
back paths to the separated target and residual .wav files.

    python sam_audio_client.py video.mp4 --description "the dog barking"
    python sam_audio_client.py video.mp4 --mask mask.npy --description "the dog barking"
"""

import argparse
import json
import urllib.request
from pathlib import Path

SERVER_URL = "http://127.0.0.1:8766/separate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_path")
    ap.add_argument("--mask", dest="mask_path", help=".npy file, bool [N, 1, H, W]. If omitted, uses entire video (all-zero mask).")
    ap.add_argument("--description", default="", help="text prompt for target sound")
    ap.add_argument("--output-dir", help="where to write .wav files (default: same dir as video)")
    args = ap.parse_args()

    video_path = str(Path(args.video_path).resolve())
    mask_path = str(Path(args.mask_path).resolve()) if args.mask_path else ""
    output_dir = args.output_dir or str(Path(video_path).parent)

    payload = json.dumps({
        "video_path": video_path,
        "mask_path": mask_path,
        "description": args.description,
        "output_dir": output_dir,
    }).encode()

    req = urllib.request.Request(
        SERVER_URL, data=payload, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())

    if "error" in result:
        raise RuntimeError(f"server error: {result['error']}")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""
How to run (make sure sam_audio_server.py is running first):

    # With mask:
    python /workspace/force-aware-video-generation/sam_audio_client.py \
        /path/to/video.mp4 \
        --mask /path/to/mask.npy \
        --description "the person speaking" \
        --output-dir /path/to/output/

    # Without mask (uses entire video):
    python /workspace/force-aware-video-generation/sam_audio_client.py \
        /workspace/force-aware-video-generation/capture_20260413_205802/video.mp4 \
        --description "peeling vegetable"

Options:
    --mask          .npy file, bool [N,1,H,W] (optional, default: entire video)
    --description   text prompt for the target sound (optional)
    --output-dir    where to save .wav files (default: same dir as video)

Output JSON:
    target_path    - isolated target audio
    residual_path  - everything else
    sample_rate    - 48000

Client only needs stdlib, no heavy dependencies.
"""
