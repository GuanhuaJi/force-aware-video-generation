#!/usr/bin/env python3
"""SAM-Audio inference client.

Sends (video, mask, description) to the running sam_audio_server and gets
back paths to the separated target and residual .wav files.

    python sam_audio_client.py video.mp4 --description "the dog barking"
    python sam_audio_client.py video.mp4 --mask mask.npy --description "the dog barking"
"""

import argparse
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

SERVER_URL = "http://127.0.0.1:8766/separate"


def get_ffmpeg_bin():
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "ffmpeg not found on PATH and imageio_ffmpeg is not installed; "
            "cannot create target-audio overlay video"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def mux_target_audio(video_path, target_audio_path, output_path):
    """Create an MP4 using original video frames and the separated target audio."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        get_ffmpeg_bin(), "-y",
        "-i", video_path,
        "-i", target_audio_path,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-shortest",
        output_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg failed while creating target-audio overlay video:\n"
            f"{proc.stderr.strip()}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_path")
    ap.add_argument("--mask", dest="mask_path", help=".npy file, bool [N, 1, H, W]. If omitted, uses entire video (all-zero mask).")
    ap.add_argument("--description", default="", help="text prompt for target sound")
    ap.add_argument("--output-dir", help="where to write .wav files (default: same dir as video)")
    ap.add_argument("--target-overlay-output",
                    help="output MP4 with original video frames and target audio "
                         "(default: <output-dir>/<video_stem>_target_overlay.mp4)")
    ap.add_argument("--no-target-overlay", action="store_true",
                    help="skip writing the target-audio overlay MP4")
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

    if not args.no_target_overlay:
        overlay_path = (
            Path(args.target_overlay_output).resolve()
            if args.target_overlay_output
            else Path(output_dir).resolve() / f"{Path(video_path).stem}_target_overlay.mp4"
        )
        mux_target_audio(video_path, result["target_path"], str(overlay_path))
        result["target_overlay_path"] = str(overlay_path)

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
    --target-overlay-output
                   MP4 with original video frames and isolated target audio
    --no-target-overlay
                   skip writing the target-audio overlay MP4

Output JSON:
    target_path    - isolated target audio
    residual_path  - everything else
    target_overlay_path
                   original video with isolated target audio
    sample_rate    - 48000

Client only needs stdlib, no heavy dependencies.
"""
