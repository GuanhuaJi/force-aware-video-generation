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
import os
import pickle
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_CONTACT_CONFIG = REPO_DIR / "contact_config.json"

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Toggle the SAM-Audio target-audio separation stage.
# When False: step 11 (sam_audio) is skipped, and step 12 (loudness) is
# computed on the original video's full audio track instead of a separated
# target wav.
USE_SAM_AUDIO = True

# GPU index for all subprocesses this pipeline spawns (tapip3d, gripper_det,
# calibrate_depth, contact, transform, loudness, etc.). Defaults to 2 so the
# pipeline doesn't contend with the servers: molmopoint+sam2 on GPU 0 and
# sam-audio on GPU 1. Child processes inherit CUDA_VISIBLE_DEVICES.
GPU = int(os.environ.get("GPU", 2))
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU)

MOLMOPOINT_URL = "http://127.0.0.1:8765/infer"
MOLMOPOINT_SHUTDOWN_URL = "http://127.0.0.1:8765/shutdown"
SAM_AUDIO_URL = "http://127.0.0.1:8766/separate"
SAM_AUDIO_SHUTDOWN_URL = "http://127.0.0.1:8766/shutdown"
SAM2_URL = "http://127.0.0.1:8767/segment"


def log(msg):
    print(f"[pipeline] {msg}", flush=True)


def _port_open(host, port, timeout=1.0):
    """True iff something is accepting on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            s.connect((host, port))
            return True
        except OSError:
            return False


def shutdown_server(url, name, wait_port=None, timeout=30):
    """POST /shutdown to a server and wait for its port to close.

    Silent no-op if the server isn't reachable (e.g. already dead).
    """
    try:
        req = urllib.request.Request(url, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            r.read()
        log(f"  sent shutdown to {name}")
    except (urllib.error.URLError, ConnectionRefusedError, OSError) as e:
        log(f"  {name} not reachable for shutdown ({e}) — assuming already stopped")
        return
    if wait_port is not None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not _port_open("127.0.0.1", wait_port):
                log(f"  {name} port {wait_port} closed")
                return
            time.sleep(0.5)
        log(f"  WARNING: {name} port {wait_port} still open after {timeout}s")


def extract_first_frame(video_path, output_path):
    """Extract the first frame from a video."""
    frame = iio.imread(video_path, index=0, plugin="pyav")
    Image.fromarray(frame).save(output_path)
    log(f"first frame -> {output_path}")
    return output_path


def ensure_capture_video_name(capture_dir):
    video_path = capture_dir / "video.mp4"
    if video_path.exists():
        return str(video_path)

    mp4_files = sorted(
        p for p in capture_dir.glob("*.mp4")
        if p.is_file() and p.name != "video_trimmed.mp4"
    )
    if len(mp4_files) == 1:
        src = mp4_files[0]
        src.rename(video_path)
        log(f"renamed input video {src.name} -> video.mp4")
        return str(video_path)
    if len(mp4_files) == 0:
        raise FileNotFoundError(
            f"{video_path} not found and no alternative .mp4 file exists in {capture_dir}"
        )
    raise RuntimeError(
        f"{video_path} not found and multiple .mp4 files exist in {capture_dir}: "
        f"{[p.name for p in mp4_files]}. Rename the intended input to video.mp4."
    )


def trim_first_video_frame(src_path, dst_path):
    """Drop frame 0 of the input video (and the matching audio duration).

    Many captures show a visible jitter between original frame 0 and 1.
    Trimming the very first frame at the source removes the jitter while
    keeping every later frame intact — far less data loss than dropping
    a whole subsampled chunk later.

    Cached: skips the ffmpeg call if dst exists and is at least as new as
    src. Returns the dst path so callers can swap their video_path.
    """
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        log(f"trim_first_frame: cached -> {dst}")
        return str(dst)

    import av as _av
    with _av.open(str(src)) as _container:
        fps = float(_container.streams.video[0].average_rate)
    one_frame_sec = 1.0 / fps

    log(f"trim_first_frame: dropping frame 0 ({one_frame_sec*1000:.2f} ms "
        f"@ {fps:.2f} fps) -> {dst}")
    # Use the ffmpeg binary that ships with imageio-ffmpeg (already a
    # transitive dep). Avoids relying on PATH.
    import imageio_ffmpeg as _iio_ff
    ffmpeg_bin = _iio_ff.get_ffmpeg_exe()
    # Output-side -ss seeks both video and audio together to roughly the
    # end-of-frame-0 timestamp; with -copyts kept off ffmpeg also resets
    # PTS to start at 0. Slightly under one frame's worth so we land
    # *inside* frame 1's display window (frame-accurate decode).
    seek_sec = one_frame_sec * 0.5
    cmd = [
        ffmpeg_bin, "-y",
        "-i", str(src),
        "-ss", f"{seek_sec}",
        "-c:v", "libx264",
        "-c:a", "aac",
        "-fps_mode", "passthrough",  # preserve VFR frame timing
        "-loglevel", "error",
        str(dst),
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg trim failed (exit {result.returncode})")
    return str(dst)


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
    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        try:
            err = json.loads(body)
            msg = err.get("error", body)
            tb = err.get("traceback", "")
            raise RuntimeError(f"molmopoint server error: {msg}\n{tb}") from e
        except json.JSONDecodeError:
            raise RuntimeError(f"molmopoint server error ({e.code}): {body}") from e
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


def call_sam2_per_point_union(video_path, points, output_path,
                              labels=None, frame_idx=0):
    """Run SAM2 once per input point, then union the resulting masks.

    Feeding multiple points to SAM2 in one call sometimes blends them into
    a single weird mask (e.g. when MolmoPoint returns one point per gripper
    instance). Running per-point and OR-ing the results sidesteps that.
    Falls back to a single call when there is only one point. Per-point
    intermediate masks are saved next to output_path with a `_pt{i}` suffix
    for inspection.
    """
    if len(points) <= 1:
        return call_sam2(video_path, points, output_path,
                         labels=labels, frame_idx=frame_idx)
    out = Path(output_path)
    log(f"  multiple points ({len(points)}) -> per-point SAM2 then union")
    union = None
    last = None
    for i, pt in enumerate(points):
        tmp = str(out.with_name(f"{out.stem}_pt{i}{out.suffix}"))
        lbl = [labels[i]] if labels is not None else [1]
        last = call_sam2(video_path, [pt], tmp, labels=lbl, frame_idx=frame_idx)
        m = np.load(tmp)["mask"]
        union = m if union is None else np.logical_or(union, m)
        log(f"    point {i+1}/{len(points)} -> {tmp} ({int(m.sum())} px)")
    np.savez(str(out), mask=union)
    log(f"  union -> {out} ({int(union.sum())} px)")
    return last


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


def select_leftmost_gripper_box(boxes, scores):
    """Pick the leftmost detected gripper box and its corresponding score."""
    if not boxes:
        return None, None
    leftmost_idx = min(
        range(len(boxes)),
        key=lambda i: ((boxes[i][0] + boxes[i][2]) * 0.5, boxes[i][0]),
    )
    score = scores[leftmost_idx] if scores and leftmost_idx < len(scores) else None
    return boxes[leftmost_idx], score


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


def sam_audio_cache_matches(meta_path, description, mask_choice):
    try:
        meta = json.loads(Path(meta_path).read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        meta.get("description") == description
        and meta.get("mask_choice") == mask_choice
    )


def loudness_cache_matches(meta_path, audio_source, sam_audio_enabled):
    try:
        meta = json.loads(Path(meta_path).read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        meta.get("audio_source") == audio_source
        and bool(meta.get("sam_audio_enabled")) == bool(sam_audio_enabled)
    )


def load_contact_config(config_path):
    defaults = {
        "contact_dist_m": 0.003,
        "min_pairs": 300,
    }
    path = Path(config_path)
    if not path.exists():
        if path == DEFAULT_CONTACT_CONFIG:
            return defaults
        raise FileNotFoundError(f"contact config not found: {path}")
    cfg = json.loads(path.read_text())
    contact_dist_m = cfg.get("contact_dist_m", cfg.get("contact-dist", defaults["contact_dist_m"]))
    min_pairs = cfg.get("min_pairs", cfg.get("min-pairs", defaults["min_pairs"]))
    contact_dist_m = float(contact_dist_m)
    min_pairs = int(min_pairs)
    if contact_dist_m <= 0:
        raise ValueError(f"contact_dist_m must be > 0, got {contact_dist_m}")
    if min_pairs < 0:
        raise ValueError(f"min_pairs must be >= 0, got {min_pairs}")
    return {
        "contact_dist_m": contact_dist_m,
        "min_pairs": min_pairs,
    }


STEPS = ["extract_frame", "molmopoint", "overlay", "sam2", "gripper", "tapip3d",
         "calibrate", "gripper_pose", "contact", "base_transform",
         "open_close", "sam_audio", "loudness", "assemble_pkl"]


def main():
    ap = argparse.ArgumentParser(description="Force-aware video generation pipeline")
    ap.add_argument("capture_dir", help="folder with video.mp4, depth.npy, april_tag_image.png")
    ap.add_argument("--object-a", required=True, help="description of object A")
    ap.add_argument("--object-b", required=True, help="description of object B")
    ap.add_argument("--start-from", choices=STEPS, default=STEPS[0],
                    help=f"resume from this step: {STEPS}")
    ap.add_argument("--subsample-factor", type=int, default=6, help="TAPIP3D: keep every Nth frame")
    ap.add_argument("--grid-spacing", type=int, default=8, help="TAPIP3D: sample every Nth pixel in mask")
    ap.add_argument("--contact-config", default=str(DEFAULT_CONTACT_CONFIG),
                    help="JSON file with contact_dist_m and min_pairs")
    ap.add_argument("--sam-audio-description", "--sam-audio-prompt",
                    dest="sam_audio_description",
                    help="text prompt for SAM-Audio (default: 'the sound of {object_a} and {object_b}')")
    ap.add_argument("--sam-audio-mask",
                    choices=["none", "object_a", "object_b", "gripper", "union"],
                    default="union",
                    help="which SAM2 mask to use for visual prompting in sam-audio. "
                         "'union' = object_a ∪ object_b ∪ gripper (default).")
    ap.add_argument("--no-sam-audio", action="store_true",
                    help="skip SAM-Audio separation and analyze the original video audio")
    ap.add_argument(
        "--calibration-mode",
        choices=["gripper_mask_scale_offset", "global"],
        default="gripper_mask_scale_offset",
        help=(
            "depth calibration strategy. Default fits one scale+offset using "
            "only the gripper mask region; 'global' keeps the previous global "
            "valid-depth region and honors --vertical-tilt."
        ),
    )
    ap.add_argument("--vertical-tilt", action="store_true",
                    help="pass --vertical-tilt to calibrate_depth (fits a "
                         "v-linear offset so top-biased-far / bottom-biased-near "
                         "tilt in monocular depth is removed).")
    ap.add_argument(
        "--rotate-base-trajectory-x-camera-z-angle",
        action="store_true",
        help="deprecated alias for --rotate-base-trajectory-y-camera-z-angle",
    )
    ap.add_argument(
        "--rotate-base-trajectory-y-camera-z-angle",
        action="store_true",
        help=(
            "after base-frame transform, rotate final trajectory positions "
            "counterclockwise around +base Y by the acute angle between "
            "camera +Z and base X"
        ),
    )
    args = ap.parse_args()
    sam_audio_enabled = USE_SAM_AUDIO and not args.no_sam_audio
    contact_cfg = load_contact_config(args.contact_config)

    capture_dir = Path(args.capture_dir).resolve()
    input_video_path = ensure_capture_video_name(capture_dir)
    # Drop frame 0 of the source video right at the top — every later step
    # then operates on the trimmed copy and stays oblivious to the trim.
    video_path = trim_first_video_frame(
        input_video_path,
        str(capture_dir / "video_trimmed.mp4"),
    )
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

    # Output subdirectories
    overlays_dir = capture_dir / "overlays"
    masks_dir = capture_dir / "masks"
    tracking_dir = capture_dir / "tracking"
    for d in [overlays_dir, masks_dir, tracking_dir]:
        d.mkdir(exist_ok=True)

    # Paths
    first_frame = str(overlays_dir / "first_frame.png")
    overlay_path = str(overlays_dir / "points.png")
    mask_a_path = str(masks_dir / "object_a.npz")
    mask_b_path = str(masks_dir / "object_b.npz")
    mask_gripper_path = str(masks_dir / "gripper.npz")
    # Per-point object_a masks. Only exist when MolmoPoint returns >1 point
    # for object_a; used as the two halves of the gripper for open/close
    # detection (step 11).
    mask_a_pt0_path = str(masks_dir / "object_a_pt0.npz")
    mask_a_pt1_path = str(masks_dir / "object_a_pt1.npz")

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
        # pipeline_result.json may not exist (prior run crashed before save).
        # Fall back to empty lists so resume doesn't crash; steps after
        # overlay/sam2 don't actually need these points.
        points_a = prev.get("object_a", {}).get("points", [])
        points_b = prev.get("object_b", {}).get("points", [])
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
        sam2_a = call_sam2_per_point_union(video_path, xy_a, mask_a_path)
        log(f"  mask_a: {sam2_a['num_frames']} frames, {sam2_a['height']}x{sam2_a['width']}")

        log(f"step 4: SAM2 segmentation for object_b='{args.object_b}'")
        sam2_b = call_sam2_per_point_union(video_path, xy_b, mask_b_path)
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
            gripper_box, gripper_score = select_leftmost_gripper_box(
                gripper_boxes, gripper_scores
            )
            if len(gripper_boxes) > 1:
                log(
                    f"  detected {len(gripper_boxes)} grippers; "
                    "using leftmost detection"
                )
            score_text = (
                f"{gripper_score:.3f}" if gripper_score is not None else "unknown"
            )
            log(f"  gripper box: {gripper_box} (score={score_text})")

            # Draw gripper bounding box overlay
            gripper_overlay_path = str(overlays_dir / "gripper.png")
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
    tracking_path = str(tracking_dir / "result.npz")
    if start <= STEPS.index("tapip3d"):
        # Seed tracking points only on the gripper mask (frame 0). object_a /
        # object_b are not tracked here — they're only consumed downstream
        # via dense depth (calibrate / contact / open_close).
        if not mask_gripper_path:
            raise RuntimeError(
                "TAPIP3D needs the gripper mask but step 5 produced none "
                "(gripper detection failed). Cannot seed tracking points.")
        mask_paths_for_tracking = [mask_gripper_path]
        log(f"step 6: TAPIP3D tracking on gripper mask only "
            f"(subsample={args.subsample_factor})")
        cmd = [
            "conda", "run", "--no-capture-output", "-n", "tapip3d_fixed",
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

    # --- Step 7: Depth calibration ---
    t0 = time.time()
    calibrated_path = str(tracking_dir / "calibrated_result.npz")
    depth_cal_vis = str(overlays_dir / "depth_calibration.png")
    depth_cal_diff_vis = str(overlays_dir / "depth_calibration_difference.png")
    if start <= STEPS.index("calibrate"):
        log(f"step 7: depth calibration ({args.calibration_mode})")
        cmd = [
            "python", str(REPO_DIR / "calibrate_depth.py"),
            "--result", tracking_path,
            "--depth-gt", depth_path,
            "--output", calibrated_path,
            "--vis-output", depth_cal_vis,
            "--diff-output", depth_cal_diff_vis,
            "--max-depth", "1.0",
        ]
        if args.calibration_mode == "gripper_mask_scale_offset":
            if not mask_gripper_path:
                raise RuntimeError(
                    "gripper_mask_scale_offset calibration needs a gripper mask, "
                    "but none is available"
                )
            cmd += ["--calibration-mask", mask_gripper_path]
        elif args.vertical_tilt:
            cmd.append("--vertical-tilt")
        result_proc = subprocess.run(cmd, text=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"calibrate_depth failed (exit {result_proc.returncode})")
    else:
        log("step 7: skipped (calibrate)")
    timings["calibrate"] = time.time() - t0

    # --- Step 8: AprilTag pose + Gripper trajectory (camera frame) ---
    t0 = time.time()
    t_robot_camera_json = str(capture_dir / "T_robot_camera.json")
    gripper_traj_path = str(tracking_dir / "gripper_trajectory.npz")
    gripper_traj_vis = str(overlays_dir / "gripper_trajectory.png")
    if start <= STEPS.index("gripper_pose"):
        # 8a: AprilTag -> T_robot_camera
        log("step 8a: AprilTag camera-to-base calibration")
        cmd = [
            "python", str(REPO_DIR / "apriltag_board_pose.py"),
            apriltag_image,
        ]
        result_proc = subprocess.run(cmd, capture_output=True, text=True)
        if result_proc.stderr:
            for line in result_proc.stderr.strip().split('\n'):
                print(f"  [apriltag] {line}", flush=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"apriltag_board_pose failed (exit {result_proc.returncode})")
        # Parse T_robot_camera from stdout (multi-line JSON followed by file paths)
        # Find the JSON object in stdout
        stdout = result_proc.stdout
        json_end = stdout.index('\n}') + 2
        apriltag_output = json.loads(stdout[:json_end])
        Path(t_robot_camera_json).write_text(json.dumps(apriltag_output, indent=2))
        log(f"  T_robot_camera -> {t_robot_camera_json}")

        # 8b: Gripper trajectory (camera frame)
        log("step 8b: gripper trajectory (camera frame)")
        gripper_pose_overlay = str(overlays_dir / "gripper_pose.mp4")
        cmd = [
            "python", str(REPO_DIR / "extract_gripper_trajectory.py"),
            "--calibrated", calibrated_path,
            "--original", tracking_path,
            "--gripper-mask", mask_gripper_path,
            "--video", video_path,
            "--output", gripper_traj_path,
            "--vis-output", gripper_traj_vis,
            "--overlay-output", gripper_pose_overlay,
            "--subsample-factor", str(args.subsample_factor),
        ]
        result_proc = subprocess.run(cmd, text=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"extract_gripper_trajectory failed (exit {result_proc.returncode})")
    else:
        log("step 8: skipped (gripper_pose)")
    timings["gripper_pose"] = time.time() - t0

    # --- Step 9: Contact detection ---
    t0 = time.time()
    contact_path = str(tracking_dir / "contact.npz")
    contact_overlay = str(overlays_dir / "contact.mp4")
    contact_plot = str(overlays_dir / "contact_pairs.png")
    contact_mask_a_path = mask_a_path

    # When object_a is described as "gripper", union object_a's SAM2 mask
    # with the gripper-detector mask so the contact / force-vector
    # computation sees the full gripper. Skip when the gripper mask is
    # missing (no detection) or when object_a is something else (e.g.
    # "carrot"), in which case the masks describe different things.
    if (mask_gripper_path and "gripper" in args.object_a.lower()
            and start <= STEPS.index("contact")
            and Path(mask_a_path).exists()
            and Path(mask_gripper_path).exists()):
        contact_mask_a_path = str(masks_dir / "object_a_union_gripper.npz")
        m_a = np.load(mask_a_path)["mask"]
        m_g = np.load(mask_gripper_path)["mask"]
        union = np.logical_or(m_a, m_g)
        np.savez(contact_mask_a_path, mask=union)
        log(f"step 9 prep: object_a ∪ gripper -> {contact_mask_a_path} "
            f"(a={int(m_a.sum())} g={int(m_g.sum())} u={int(union.sum())} px)")

    if start <= STEPS.index("contact"):
        log("step 9: contact detection (A <-> B) "
            f"contact_dist_m={contact_cfg['contact_dist_m']} "
            f"min_pairs={contact_cfg['min_pairs']} "
            f"config={args.contact_config}")
        cmd = [
            "python", str(REPO_DIR / "detect_contact.py"),
            "--calibrated", calibrated_path,
            "--mask-a", contact_mask_a_path,
            "--mask-b", mask_b_path,
            "--video", video_path,
            "--output", contact_path,
            "--overlay-output", contact_overlay,
            "--plot-output", contact_plot,
            "--subsample-factor", str(args.subsample_factor),
            "--contact-dist", str(contact_cfg["contact_dist_m"]),
            "--min-pairs", str(contact_cfg["min_pairs"]),
        ]
        result_proc = subprocess.run(cmd, text=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"detect_contact failed (exit {result_proc.returncode})")
    else:
        log("step 9: skipped (contact)")
    timings["contact"] = time.time() - t0

    # --- Step 10: Transform trajectory + contact normals to base frame ---
    t0 = time.time()
    gripper_base_path = str(tracking_dir / "gripper_trajectory_base.npz")
    gripper_base_vis = str(overlays_dir / "gripper_base")
    if start <= STEPS.index("base_transform"):
        log("step 10: transform to base frame (trajectory + contact normals)")
        cmd = [
            "python", str(REPO_DIR / "transform_to_base.py"),
            "--trajectory", gripper_traj_path,
            "--contact", contact_path,
            "--t-robot-camera", t_robot_camera_json,
            "--output", gripper_base_path,
            "--vis-output", gripper_base_vis + ".png",
        ]
        if (args.rotate_base_trajectory_y_camera_z_angle
                or args.rotate_base_trajectory_x_camera_z_angle):
            cmd += ["--rotate-base-trajectory-y-camera-z-angle"]
        result_proc = subprocess.run(cmd, text=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"transform_to_base failed (exit {result_proc.returncode})")
    else:
        log("step 10: skipped (base_transform)")
    timings["base_transform"] = time.time() - t0

    # --- Step 11: Gripper open/close detection ---
    # Computes per-frame min 3D distance between the two SAM2 per-point
    # masks of object_a (typical gripper case: MolmoPoint returns one point
    # per finger -> two masks). Hysteresis: close<5cm, open>5.9cm.
    # Skipped cleanly when only a single point came back (no per-point masks).
    t0 = time.time()
    open_close_path = str(tracking_dir / "open_close.npz")
    open_close_plot = str(overlays_dir / "open_close.png")
    open_close_overlay = str(overlays_dir / "contact_open_close.mp4")
    open_close_available = (Path(mask_a_pt0_path).exists()
                            and Path(mask_a_pt1_path).exists())
    if start <= STEPS.index("open_close"):
        if open_close_available:
            log("step 11: gripper open/close detection (hysteresis 5cm/5.9cm)")
            cmd = [
                "python", str(REPO_DIR / "detect_open_close.py"),
                "--calibrated", calibrated_path,
                "--mask-pt0", mask_a_pt0_path,
                "--mask-pt1", mask_a_pt1_path,
                "--output", open_close_path,
                "--plot-output", open_close_plot,
                "--overlay-input", contact_overlay,
                "--overlay-output", open_close_overlay,
                "--threshold-m", "0.05",
                "--open-threshold-m", "0.059",
            ]
            result_proc = subprocess.run(cmd, text=True)
            if result_proc.returncode != 0:
                raise RuntimeError(
                    f"detect_open_close failed (exit {result_proc.returncode})")
        else:
            log("step 11: skipped (no per-point masks for object_a "
                "- MolmoPoint returned <=1 point)")
    else:
        log("step 11: skipped (open_close)")
    timings["open_close"] = time.time() - t0

    # --- Step 12: SAM-Audio separation ---
    t0 = time.time()
    audio_dir = capture_dir / "audio"
    # Cache key derived from the trimmed-video stem so this matches what
    # sam_audio_server.py actually writes (`{stem}_target.wav` / `_residual.wav`).
    _sa_stem = Path(video_path).stem
    sam_audio_target = str(audio_dir / f"{_sa_stem}_target.wav")
    sam_audio_residual = str(audio_dir / f"{_sa_stem}_residual.wav")
    sam_audio_meta_path = audio_dir / f"{_sa_stem}_sam_audio_request.json"
    explicit_sam_audio_description = args.sam_audio_description is not None
    sam_audio_description = args.sam_audio_description or \
        f"the sound of {args.object_a} and {args.object_b}"
    union_mask_path = str(masks_dir / "sam_audio_union.npz")
    if not sam_audio_enabled:
        log("step 12: skipped (SAM-Audio disabled; loudness will use full video audio)")
        sam_audio_target = None
        sam_audio_residual = None
    elif (Path(sam_audio_target).exists() and Path(sam_audio_residual).exists()
          and start < STEPS.index("sam_audio")
          and (
              not explicit_sam_audio_description
              or sam_audio_cache_matches(
                  sam_audio_meta_path,
                  sam_audio_description,
                  args.sam_audio_mask,
              )
          )):
        # Resuming from an earlier step (e.g. --start-from contact) and the
        # audio outputs are already on disk from a prior run. Skip re-running
        # SAM-Audio (which is the slowest GPU step) and reuse the cache.
        log(f"step 12: skipped (cached: {sam_audio_target} exists)")
    elif start <= STEPS.index("sam_audio"):
        audio_dir.mkdir(exist_ok=True)

        # sam-audio server is started by start_servers.sh and kept running.
        # Fail loud if the port isn't open.
        if not _port_open("127.0.0.1", 8766):
            raise RuntimeError(
                "sam-audio server not reachable on 127.0.0.1:8766. "
                "Start it via: bash start_servers.sh")
        log("step 12: sam-audio server reachable on :8766")

        # Resolve which mask to send to SAM-Audio.
        if args.sam_audio_mask == "none":
            sam_audio_mask_path = ""
        elif args.sam_audio_mask == "object_a":
            sam_audio_mask_path = mask_a_path
        elif args.sam_audio_mask == "object_b":
            sam_audio_mask_path = mask_b_path
        elif args.sam_audio_mask == "gripper":
            sam_audio_mask_path = mask_gripper_path or ""
        elif args.sam_audio_mask == "union":
            # object_a ∪ object_b ∪ gripper (only include gripper if detected)
            parts = [mask_a_path, mask_b_path]
            if mask_gripper_path:
                parts.append(mask_gripper_path)
            union = None
            for p in parts:
                m = np.load(p)["mask"]
                union = m if union is None else np.logical_or(union, m)
            np.savez(union_mask_path, mask=union)
            log(f"  union mask -> {union_mask_path} "
                f"({union.sum()} True pixels over {union.shape})")
            sam_audio_mask_path = union_mask_path
        else:
            raise ValueError(f"unknown sam-audio-mask choice: {args.sam_audio_mask}")

        log(f"step 12: SAM-Audio separation (desc='{sam_audio_description}', "
            f"mask={args.sam_audio_mask})")
        sa_result = call_sam_audio(
            video_path=video_path,
            description=sam_audio_description,
            mask_path=sam_audio_mask_path,
            output_dir=str(audio_dir),
        )
        sam_audio_target = sa_result["target_path"]
        sam_audio_residual = sa_result["residual_path"]
        sam_audio_meta_path.write_text(json.dumps({
            "description": sam_audio_description,
            "mask_choice": args.sam_audio_mask,
            "video_path": video_path,
            "target_path": sam_audio_target,
            "residual_path": sam_audio_residual,
        }, indent=2, sort_keys=True))
        log(f"  target   -> {sam_audio_target}")
        log(f"  residual -> {sam_audio_residual}")
        # Leaves sam-audio running; it is managed externally.
    else:
        log("step 12: skipped (sam_audio)")
    timings["sam_audio"] = time.time() - t0

    # --- Step 13: Loudness analysis ---
    # When enabled, analyze the separated target wav.
    # When disabled, analyze the original video's full audio track.
    t0 = time.time()
    loudness_path = str(audio_dir / "loudness.npz")
    loudness_plot = str(overlays_dir / "loudness.png")
    loudness_meta_path = audio_dir / "loudness_request.json"
    loudness_source = sam_audio_target if sam_audio_enabled else video_path
    if (Path(loudness_path).exists()
            and start < STEPS.index("loudness")
            and loudness_cache_matches(
                loudness_meta_path,
                loudness_source,
                sam_audio_enabled,
            )):
        # Resuming from before loudness; reuse cached output only when it was
        # computed from the same audio source.
        log(f"step 13: skipped (cached: {loudness_path} exists)")
    elif start <= STEPS.index("loudness"):
        audio_dir.mkdir(exist_ok=True)
        log(f"step 13: loudness analysis on "
            f"{'SAM-Audio target' if sam_audio_enabled else 'original video audio'}")
        # analyze_loudness.py takes --video but PyAV accepts .wav via the same path.
        cmd = [
            "python", str(REPO_DIR / "analyze_loudness.py"),
            "--video", loudness_source,
            "--output", loudness_path,
            "--plot", loudness_plot,
        ]
        result_proc = subprocess.run(cmd, text=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"analyze_loudness failed (exit {result_proc.returncode})")
        loudness_meta_path.write_text(json.dumps({
            "audio_source": loudness_source,
            "sam_audio_enabled": sam_audio_enabled,
        }, indent=2, sort_keys=True))
    else:
        log("step 13: skipped (loudness)")
    timings["loudness"] = time.time() - t0

    # --- Step 14: Assemble final PKL ---
    t0 = time.time()
    pkl_path = str(capture_dir / "pipeline_outputs.pkl")
    if start <= STEPS.index("assemble_pkl"):
        log("step 14: assembling final PKL")

        # Load gripper trajectory (base frame)
        traj_base = np.load(gripper_base_path)
        rotations = traj_base["rotations"]      # (T, 3, 3)
        translations = traj_base["translations"]  # (T, 3)
        T_track = len(rotations)

        # Build 4x4 pose matrices, relative to frame 0
        poses = np.zeros((T_track, 4, 4), dtype=np.float32)
        for i in range(T_track):
            poses[i, :3, :3] = rotations[i]
            poses[i, :3, 3] = translations[i]
            poses[i, 3, 3] = 1.0
        T0_inv = np.linalg.inv(poses[0])
        poses_rel = np.array([T0_inv @ poses[i] for i in range(T_track)], dtype=np.float32)

        # Load contact data (camera-frame file has pair_counts & mean_distances)
        contact_data = np.load(str(capture_dir / "tracking" / "contact.npz"))
        contact_pair_counts = contact_data["contact_pair_counts"]
        contact_mean_dists = contact_data.get("contact_mean_distances")

        # Contact in base frame
        c_flags = traj_base["contact_flags"]      # (T,)
        c_normals = traj_base["contact_normals"]   # (T, 3)
        c_centers = traj_base["contact_centers"]   # (T, 3)

        # Load loudness and align to tracking frames
        loud_data = np.load(loudness_path)
        lufs_all = loud_data["lufs"]        # (N_audio,) at video fps
        linear_all = loud_data["linear"]    # (N_audio,)

        # Get video fps
        import av as _av
        _container = _av.open(video_path)
        _vstream = _container.streams.video[0]
        video_fps = float(_vstream.average_rate)
        video_duration = float(_vstream.duration * _vstream.time_base)
        _container.close()

        # Map tracking frame -> audio frame (time-based, since video fps != audio fps)
        subsample = args.subsample_factor
        audio_fps = float(loud_data["fps"])
        lufs_aligned = np.full(T_track, np.nan)
        linear_aligned = np.full(T_track, 1.0)
        for t in range(T_track):
            time_sec = t * subsample / video_fps
            audio_idx = int(round(time_sec * audio_fps))
            if audio_idx < len(lufs_all):
                lufs_aligned[t] = lufs_all[audio_idx]
                linear_aligned[t] = linear_all[audio_idx]

        # Optional gripper open/close (from step 11). Missing when MolmoPoint
        # returned only one point for object_a — leave fields out in that case.
        gripper_is_open = None
        gripper_min_dist = None
        gripper_threshold_m = None
        gripper_open_threshold_m = None
        if Path(open_close_path).exists():
            oc = np.load(open_close_path)
            gripper_is_open = oc["is_open"].astype(bool)
            gripper_min_dist = oc["min_dist"].astype(np.float32)
            gripper_threshold_m = float(oc["threshold_m"])
            if "open_threshold_m" in oc.files:
                gripper_open_threshold_m = float(oc["open_threshold_m"])

        # Build per-frame dicts
        frames_list = []
        for t in range(T_track):
            frame_dict = {
                "frame_index": t,
                "time_sec": float(t * subsample / video_fps),
                "pose_matrix_4x4_base_rel_to_frame0": poses_rel[t],
                "raw_forces_before_gating": [],
                "original_audio_lufs": float(lufs_aligned[t]),
                "original_audio_linear_loudness": float(linear_aligned[t]),
            }
            if gripper_is_open is not None and t < len(gripper_is_open):
                frame_dict["gripper_is_open"] = bool(gripper_is_open[t])
                frame_dict["gripper_min_dist_m"] = (
                    float(gripper_min_dist[t])
                    if not np.isnan(gripper_min_dist[t]) else None
                )
            if c_flags[t]:
                n_pairs = int(contact_pair_counts[t])
                mean_dist = float(contact_mean_dists[t]) if contact_mean_dists is not None else 0.0
                frame_dict["raw_forces_before_gating"] = [{
                    "center_xyz_base": c_centers[t].astype(np.float64),
                    "direction_xyz_base": c_normals[t].astype(np.float64),
                    "num_pairs": n_pairs,
                    "mean_pair_distance_m": mean_dist,
                    "importance_score": float(n_pairs * 200.0),
                }]
            frames_list.append(frame_dict)

        # Assemble top-level dict
        pkl_data = {
            "pose_base_source": gripper_base_path,
            "force_base_source": str(capture_dir / "tracking" / "contact.npz"),
            "original_audio_loudness_source": loudness_path,
            "audio_source_video": video_path,
            "loudness_audio_source": loudness_source,
            "sam_audio_enabled": sam_audio_enabled,
            "frame_step": subsample,
            "fps": video_fps,
            "audio_source_duration_sec": video_duration,
            "time_alignment": "uniform_over_audio_source_video_duration",
            "num_frames": T_track,
            "loudness_method": "pyloudnorm_integrated_loudness_lufs",
            "linear_min_lufs": -70.0,
            "frames": frames_list,
        }
        if sam_audio_enabled:
            pkl_data["sam_audio_target_wav"] = sam_audio_target
            pkl_data["sam_audio_description"] = sam_audio_description
            pkl_data["sam_audio_mask_choice"] = args.sam_audio_mask
        if gripper_is_open is not None:
            pkl_data["gripper_open_close_source"] = open_close_path
            # threshold_m is the OPEN -> CLOSE threshold; open_threshold_m
            # is the CLOSE -> OPEN threshold (hysteresis upper edge).
            pkl_data["gripper_open_close_threshold_m"] = gripper_threshold_m
            if gripper_open_threshold_m is not None:
                pkl_data["gripper_open_close_open_threshold_m"] = gripper_open_threshold_m

        with open(pkl_path, "wb") as f:
            pickle.dump(pkl_data, f)
        log(f"  PKL saved -> {pkl_path}")
    else:
        log("step 14: skipped (assemble_pkl)")
    timings["assemble_pkl"] = time.time() - t0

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
        "tracking": {"path": tracking_path, "calibrated_path": calibrated_path, "subsample_factor": args.subsample_factor},
        "gripper_trajectory": {"camera_frame": gripper_traj_path, "base_frame": gripper_base_path},
        "T_robot_camera": t_robot_camera_json,
        "contact": {"path": contact_path},
        "loudness": {"path": loudness_path, "plot": loudness_plot, "source": loudness_source},
        "pipeline_pkl": pkl_path,
        "timings": {k: round(v, 1) for k, v in timings.items()},
        "total_time": round(total, 1),
    }
    if sam_audio_enabled:
        result["sam_audio"] = {
            "target": sam_audio_target,
            "residual": sam_audio_residual,
            "description": sam_audio_description,
            "mask_choice": args.sam_audio_mask,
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

Input folder must contain: video.mp4, depth.npy, april_tag_image.png
Output: pipeline_result.json in the capture folder.

--------------------------------------------------------------------------
All possible --start-from values (in order):

    extract_frame    step 1  — extract first frame from video.mp4
    molmopoint       step 2  — locate object_a / object_b (MolmoPoint)
    overlay          step 3  — draw points on first frame
    sam2             step 4  — SAM2 masks for object_a + object_b
    gripper          step 5  — gripper detection + SAM2 gripper mask
    tapip3d          step 6  — 3D point tracking
    calibrate        step 7  — depth calibration (use --vertical-tilt)
    gripper_pose     step 8  — AprilTag T_robot_camera + gripper trajectory
    contact          step 9  — object_a ↔ object_b contact detection
    base_transform   step 10 — camera-frame → base-frame transforms
    sam_audio        step 11 — SAM-Audio target-audio separation
    loudness         step 12 — LUFS loudness on SAM-Audio target wav
    assemble_pkl     step 13 — write pipeline_outputs.pkl

Example — rerun from calibration with vertical-tilt correction:

    python /home/force-aware-video-generation/pipeline.py \
        /home/force-aware-video-generation/carrot2 \
        --object-a "yellow peeler" \
        --object-b "carrot" \
        --start-from calibrate \
        --vertical-tilt


            python /home/force-aware-video-generation/pipeline.py \
        /home/force-aware-video-generation/carrot4 \
        --object-a "yellow peeler" \
        --object-b "carrot" \
        --vertical-tilt


        python /home/force-aware-video-generation/pipeline.py \
        /home/force-aware-video-generation/carrot5 \
        --object-a "yellow peeler" \
        --object-b "carrot" \
        --vertical-tilt --start-from "contact"


                python /home/guanhuaji/force-aware-video-generation/pipeline.py \
        /home/guanhuaji/force-aware-video-generation/capture_20260423_191310 \
        --object-a "gripper" \
        --object-b "table" \
        --vertical-tilt --start-from "contact"


        python /home/guanhuaji/force-aware-video-generation/pipeline.py \
        /home/guanhuaji/force-aware-video-generation/book \
        --object-a "gripper" \
        --object-b "table" \
        --vertical-tilt


        python /home/guanhuaji/force-aware-video-generation/pipeline.py \
        /home/guanhuaji/force-aware-video-generation/magazine \
        --object-a "gripper" \
        --object-b "table" \
        --vertical-tilt


                python /home/guanhuaji/force-aware-video-generation/pipeline.py \
        /home/guanhuaji/see/1 \
        --object-a "gripper" \
        --object-b "table" \
        --start-from calibrate
        --vertical-tilt \



python sam_audio_client.py   /home/guanhuaji/video-generation/force_awared_results/peeling2/step1_inputs/video.mp4   \
    --description "peeling cucumber"   --output-dir /home/guanhuaji/video-generation/force_awared_results/peeling2
"""
