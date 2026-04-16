#!/usr/bin/env python3
"""Force-aware video generation pipeline.

Takes a capture folder (containing video.mp4, depth.npy, april_tag_image.png)
and two object descriptions, then:
1. Extracts the first frame from video.mp4
2. Calls MolmoPoint to locate object_a and object_b in the first frame

Usage:
    python pipeline.py <capture_folder> --object-a "the knife" --object-b "the potato"
"""

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


MOLMOPOINT_URL = "http://127.0.0.1:8765/infer"
SAM_AUDIO_URL = "http://127.0.0.1:8766/separate"
SAM2_URL = "http://127.0.0.1:8767/segment"


def log(msg):
    print(f"[pipeline] {msg}", flush=True)


def extract_first_frame(video_path, output_path):
    """Extract the first frame from a video."""
    frame = iio.imread(video_path, index=0, plugin="pyav")
    Image.fromarray(frame).save(output_path)
    log(f"first frame -> {output_path}")
    return output_path


def draw_points_overlay(image_path, objects, output_path):
    """Draw labeled points for multiple objects onto the image.

    objects: list of (label, points, color) where points is the raw molmopoint output.
    """
    image = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = image.size
    r = max(10, min(w, h) // 30)
    lw = max(3, r // 3)

    for label, points, color in objects:
        for pt in points:
            # molmopoint returns [confidence, ?, x, y]
            x, y = pt[-2], pt[-1]
            if np.isnan(x) or np.isnan(y):
                continue
            fill = color + (180,)
            outline = (255, 255, 255, 255)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=outline, width=lw)
            draw.line((x - r * 1.5, y, x + r * 1.5, y), fill=outline, width=lw)
            draw.line((x, y - r * 1.5, x, y + r * 1.5), fill=outline, width=lw)
            draw.text((x + r + 4, y - r - 4), label, fill=outline)

    composed = Image.alpha_composite(image, overlay).convert("RGB")
    composed.save(output_path)
    log(f"overlay saved -> {output_path}")
    return output_path


def call_molmopoint(image_path, prompt):
    """Call MolmoPoint server to locate an object. Returns list of [x, y] points."""
    payload = json.dumps({"image_path": image_path, "prompt": prompt}).encode()
    req = urllib.request.Request(
        MOLMOPOINT_URL, data=payload, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
    if "error" in result:
        raise RuntimeError(f"molmopoint error: {result['error']}")
    return result["points"]


def call_sam2(video_path, points, output_path, labels=None, frame_idx=0):
    """Call SAM2 server to segment an object through the video. Returns result dict."""
    payload = json.dumps({
        "video_path": video_path,
        "points": points,
        "labels": labels or [1] * len(points),
        "frame_idx": frame_idx,
        "output_path": output_path,
    }).encode()
    req = urllib.request.Request(
        SAM2_URL, data=payload, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
    if "error" in result:
        raise RuntimeError(f"sam2 error: {result['error']}")
    return result


def call_sam2_box(video_path, box, output_path, frame_idx=0):
    """Call SAM2 server with a bounding box prompt. Returns result dict."""
    payload = json.dumps({
        "video_path": video_path,
        "box": box,
        "frame_idx": frame_idx,
        "output_path": output_path,
    }).encode()
    req = urllib.request.Request(
        SAM2_URL, data=payload, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
    if "error" in result:
        raise RuntimeError(f"sam2 error: {result['error']}")
    return result


def detect_gripper(image_path):
    """Run gripper detection via subprocess in gripper_det env. Returns boxes and scores."""
    result = subprocess.run(
        ["conda", "run", "-n", "gripper_det",
         "python", str(REPO_DIR / "detect_gripper.py"), image_path],
        capture_output=True, text=True,
    )
    # stderr has warnings, print them
    if result.stderr:
        for line in result.stderr.strip().split('\n'):
            print(f"  [gripper] {line}", flush=True)
    if result.returncode != 0:
        raise RuntimeError(f"detect_gripper failed (exit {result.returncode})")
    data = json.loads(result.stdout)
    return data["boxes"], data["scores"]


def call_sam_audio(video_path, description, mask_path="", output_dir=""):
    """Call SAM-Audio server to separate audio. Returns result dict."""
    payload = json.dumps({
        "video_path": video_path,
        "mask_path": mask_path,
        "description": description,
        "output_dir": output_dir or str(Path(video_path).parent),
    }).encode()
    req = urllib.request.Request(
        SAM_AUDIO_URL, data=payload, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
    if "error" in result:
        raise RuntimeError(f"sam-audio error: {result['error']}")
    return result


STEPS = ["extract_frame", "molmopoint", "overlay", "sam2", "gripper", "tapip3d"]


def main():
    ap = argparse.ArgumentParser(description="Force-aware video generation pipeline")
    ap.add_argument("capture_dir", help="folder with video.mp4, depth.npy, april_tag_image.png")
    ap.add_argument("--object-a", required=True, help="description of object A")
    ap.add_argument("--object-b", required=True, help="description of object B")
    ap.add_argument("--start-from", choices=STEPS, default=STEPS[0],
                    help=f"resume from this step: {STEPS}")
    ap.add_argument("--subsample-factor", type=int, default=6, help="TAPIP3D: keep every Nth frame")
    ap.add_argument("--grid-spacing", type=int, default=8, help="TAPIP3D: sample every Nth pixel in mask")
    args = ap.parse_args()

    capture_dir = Path(args.capture_dir).resolve()
    video_path = str(capture_dir / "video.mp4")
    depth_path = str(capture_dir / "depth.npy")
    apriltag_image = str(capture_dir / "april_tag_image.png")

    start = STEPS.index(args.start_from)
    t_pipeline = time.time()
    timings = {}

    # Load previous results if resuming
    result_path = str(capture_dir / "pipeline_result.json")
    prev = {}
    if start > 0 and Path(result_path).exists():
        prev = json.loads(Path(result_path).read_text())
        log(f"loaded previous results from {result_path}")

    # Paths
    first_frame = str(capture_dir / "first_frame.png")
    overlay_path = str(capture_dir / "points_overlay.png")
    mask_a_path = str(capture_dir / "mask_a.npz")
    mask_b_path = str(capture_dir / "mask_b.npz")
    mask_gripper_path = str(capture_dir / "mask_gripper.npz")

    # --- Step 1: Extract first frame ---
    t0 = time.time()
    if start <= STEPS.index("extract_frame"):
        log("step 1: extracting first frame")
        extract_first_frame(video_path, first_frame)
    else:
        log("step 1: skipped (extract_frame)")
    timings["extract_frame"] = time.time() - t0

    # --- Step 2: Locate objects with MolmoPoint ---
    t0 = time.time()
    if start <= STEPS.index("molmopoint"):
        log(f"step 2: locating object_a='{args.object_a}'")
        points_a = call_molmopoint(first_frame, f"point to {args.object_a}")
        log(f"  object_a points: {points_a}")

        log(f"step 2: locating object_b='{args.object_b}'")
        points_b = call_molmopoint(first_frame, f"point to {args.object_b}")
        log(f"  object_b points: {points_b}")
    else:
        log("step 2: skipped (molmopoint)")
        points_a = prev["object_a"]["points"]
        points_b = prev["object_b"]["points"]
    timings["molmopoint"] = time.time() - t0

    # --- Step 3: Overlay points on first frame ---
    t0 = time.time()
    if start <= STEPS.index("overlay"):
        draw_points_overlay(first_frame, [
            (args.object_a, points_a, (255, 64, 64)),    # red
            (args.object_b, points_b, (64, 128, 255)),   # blue
        ], overlay_path)
    else:
        log("step 3: skipped (overlay)")
    timings["overlay"] = time.time() - t0

    # --- Step 4: SAM2 video segmentation ---
    t0 = time.time()
    if start <= STEPS.index("sam2"):
        xy_a = [[pt[-2], pt[-1]] for pt in points_a]
        xy_b = [[pt[-2], pt[-1]] for pt in points_b]

        log(f"step 4: SAM2 segmentation for object_a='{args.object_a}'")
        sam2_a = call_sam2(video_path, xy_a, mask_a_path)
        log(f"  mask_a: {sam2_a['num_frames']} frames, {sam2_a['height']}x{sam2_a['width']}")

        log(f"step 4: SAM2 segmentation for object_b='{args.object_b}'")
        sam2_b = call_sam2(video_path, xy_b, mask_b_path)
        log(f"  mask_b: {sam2_b['num_frames']} frames, {sam2_b['height']}x{sam2_b['width']}")
    else:
        log("step 4: skipped (sam2)")
    timings["sam2"] = time.time() - t0

    # --- Step 5: Gripper detection + SAM2 box segmentation ---
    t0 = time.time()
    if start <= STEPS.index("gripper"):
        log("step 5: detecting gripper")
        gripper_boxes, gripper_scores = detect_gripper(first_frame)
        if gripper_boxes:
            gripper_box = gripper_boxes[0]
            log(f"  gripper box: {gripper_box} (score={gripper_scores[0]:.3f})")

            # Draw gripper bounding box overlay
            gripper_overlay_path = str(capture_dir / "gripper_overlay.png")
            img = Image.open(first_frame).convert("RGBA")
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(overlay)
            lw = max(3, min(img.size) // 150)
            for box, score in zip(gripper_boxes, gripper_scores):
                x1, y1, x2, y2 = box
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0, 255), width=lw)
                draw.text((x1, y1 - 12), f"gripper {score:.2f}", fill=(0, 255, 0, 255))
            Image.alpha_composite(img, overlay).convert("RGB").save(gripper_overlay_path)
            log(f"  gripper overlay -> {gripper_overlay_path}")

            log("step 5: SAM2 segmentation for gripper")
            sam2_gripper = call_sam2_box(video_path, gripper_box, mask_gripper_path)
            log(f"  mask_gripper: {sam2_gripper['num_frames']} frames, {sam2_gripper['height']}x{sam2_gripper['width']}")
        else:
            log("  WARNING: no gripper detected!")
            gripper_box = None
            mask_gripper_path = None
            gripper_scores = []
    else:
        log("step 5: skipped (gripper)")
        gripper_box = prev.get("gripper", {}).get("box")
        gripper_scores = [prev.get("gripper", {}).get("score")] if prev.get("gripper", {}).get("score") else []
    timings["gripper"] = time.time() - t0

    # --- Step 6: TAPIP3D point tracking ---
    t0 = time.time()
    tracking_path = str(capture_dir / "tracking_result.npz")
    if start <= STEPS.index("tapip3d"):
        # Collect all available mask paths
        mask_paths_for_tracking = [p for p in [mask_a_path, mask_b_path, mask_gripper_path] if p]
        log(f"step 6: TAPIP3D tracking ({len(mask_paths_for_tracking)} masks, subsample={args.subsample_factor})")
        cmd = [
            "conda", "run", "--no-capture-output", "-n", "tapip3d",
            "python", "-u", str(REPO_DIR / "run_tapip3d.py"),
            "--video", video_path,
            "--mask-paths", *mask_paths_for_tracking,
            "--output", tracking_path,
            "--subsample-factor", str(args.subsample_factor),
            "--grid-spacing", str(args.grid_spacing),
        ]
        result_proc = subprocess.run(cmd, text=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"TAPIP3D failed (exit {result_proc.returncode})")
        log(f"  tracking result -> {tracking_path}")
    else:
        log("step 6: skipped (tapip3d)")
    timings["tapip3d"] = time.time() - t0

    # --- Timing summary ---
    total = time.time() - t_pipeline
    log("--- timing summary ---")
    for step, dt in timings.items():
        log(f"  {step}: {dt:.1f}s")
    log(f"  total: {total:.1f}s")

    # --- Save result ---
    result = {
        "capture_dir": str(capture_dir),
        "video_path": video_path,
        "depth_path": depth_path,
        "apriltag_image": apriltag_image,
        "first_frame": first_frame,
        "points_overlay": overlay_path,
        "object_a": {"description": args.object_a, "points": points_a, "mask_path": mask_a_path},
        "object_b": {"description": args.object_b, "points": points_b, "mask_path": mask_b_path},
        "gripper": {"box": gripper_box, "score": gripper_scores[0] if gripper_scores else None, "mask_path": mask_gripper_path},
        "tracking": {"path": tracking_path, "subsample_factor": args.subsample_factor},
        "timings": {k: round(v, 1) for k, v in timings.items()},
        "total_time": round(total, 1),
    }
    Path(result_path).write_text(json.dumps(result, indent=2))
    log(f"result saved to {result_path}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""
How to run:

1. Start servers first (in a separate terminal):
    bash /workspace/force-aware-video-generation/start_servers.sh

2. Run full pipeline:
    python /workspace/force-aware-video-generation/pipeline.py \
        /workspace/force-aware-video-generation/capture_20260413_205802 \
        --object-a "yellow peeler" \
        --object-b "white radish"

3. Resume from a specific step (uses previous pipeline_result.json):
    python /workspace/force-aware-video-generation/pipeline.py \
        /workspace/force-aware-video-generation/capture_20260413_205802 \
        --object-a "yellow peeler" \
        --object-b "white radish" \
        --start-from gripper

Steps: extract_frame -> molmopoint -> overlay -> sam2 -> gripper

Input folder must contain: video.mp4, depth.npy, april_tag_image.png
Output: pipeline_result.json in the capture folder.
"""
