#!/usr/bin/env python3
"""Force-aware video generation pipeline (hand version).

Variant of pipeline.py where the target is a human/robot HAND rather than a
two-finger gripper. object_a is hardcoded to 'index finger'; the gripper
detection step is removed.

Usage:
    python pipeline_hand.py <capture_folder> --object-b "the potato"

Depth input convention:
    - depth.npy: metric depth in meters, used directly
    - depth.png: grayscale visualization depth converted as black=3m, white=0m
    - neither: generate sparse AprilTag depth from the first frame
    - intrinsics.json: optional fx/fy/cx/cy passed to depth calibration
    - april_tag_intrinsics.json: optional fx/fy/cx/cy passed to camera-to-base calibration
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
CONVERT_DEPTH_PNG_TO_METERS = REPO_DIR / "convert_depth_png_to_meters.py"

import cv2
import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Toggle the SAM-Audio target-audio separation stage.
# When False: step 11 (sam_audio) is skipped, and step 12 (loudness) is
# computed on the original video's full audio track instead of a separated
# target wav.
USE_SAM_AUDIO = True

# object_a is hardcoded (was a CLI arg in the gripper pipeline).
OBJECT_A = "index finger tip"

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


def resolve_calibration_depth_path(capture_dir, tracking_dir):
    """Resolve the depth map used by calibrate_depth.py.

    Mirrors run_contact_pipeline.py's convention: depth.npy is already metric
    depth in meters; depth.png is a grayscale depth visualization converted to
    meters by convert_depth_png_to_meters.py.
    """
    depth_npy_candidates = [
        capture_dir / "depth.npy",
        capture_dir / "input" / "depth.npy",
        capture_dir / "step1_inputs" / "depth.npy",
    ]
    depth_png_candidates = [
        capture_dir / "depth.png",
        capture_dir / "input" / "depth.png",
        capture_dir / "step1_inputs" / "depth.png",
    ]
    converted_depth_npy = tracking_dir / "real_depth_meters.npy"
    apriltag_depth_npy = capture_dir / "apriltag_depth.npy"

    depth_npy = next((p for p in depth_npy_candidates if p.exists()), None)
    if depth_npy is not None:
        return str(depth_npy), "input_depth_npy", None

    depth_png = next((p for p in depth_png_candidates if p.exists()), None)
    if depth_png is not None:
        return str(converted_depth_npy), "input_depth_png", str(depth_png)

    return str(apriltag_depth_npy), "apriltag_sparse", None


def resolve_intrinsics_json_path(capture_dir):
    candidates = [
        capture_dir / "intrinsics.json",
        capture_dir / "input" / "intrinsics.json",
        capture_dir / "step1_inputs" / "intrinsics.json",
    ]
    return next((p for p in candidates if p.exists()), None)


def resolve_april_tag_intrinsics_json_path(capture_dir):
    candidates = [
        capture_dir / "april_tag_intrinsics.json",
        capture_dir / "input" / "april_tag_intrinsics.json",
        capture_dir / "step1_inputs" / "april_tag_intrinsics.json",
    ]
    return next((p for p in candidates if p.exists()), None)


def load_intrinsics_json(path):
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {
        "fx": float(data["fx"]),
        "fy": float(data["fy"]),
        "cx": float(data["cx"]),
        "cy": float(data["cy"]),
        "width": int(data["width"]) if "width" in data else None,
        "height": int(data["height"]) if "height" in data else None,
    }


def read_depth_hw(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        return int(arr.shape[0]), int(arr.shape[1])
    with Image.open(path) as image:
        width, height = image.size
    return int(height), int(width)


def scale_intrinsics_to_depth_shape(intrinsics, depth_hw):
    if intrinsics is None:
        return None
    src_w = intrinsics.get("width")
    src_h = intrinsics.get("height")
    if src_w is None or src_h is None:
        return dict(intrinsics)

    dst_h, dst_w = depth_hw
    scaled = dict(intrinsics)
    scaled["fx"] *= (dst_w - 1) / max(src_w - 1, 1)
    scaled["cx"] *= (dst_w - 1) / max(src_w - 1, 1)
    scaled["fy"] *= (dst_h - 1) / max(src_h - 1, 1)
    scaled["cy"] *= (dst_h - 1) / max(src_h - 1, 1)
    scaled["width"] = dst_w
    scaled["height"] = dst_h
    return scaled


def write_object_a_masked_depth(depth_path, mask_path, output_path):
    depth = np.load(depth_path).astype(np.float32)
    mask_data = np.load(mask_path)
    mask = np.asarray(mask_data["mask"])
    if mask.ndim == 4:
        mask0 = mask[0, 0]
    elif mask.ndim == 3:
        mask0 = mask[0]
    elif mask.ndim == 2:
        mask0 = mask
    else:
        raise ValueError(f"Unsupported object_a mask shape: {mask.shape}")

    mask0 = mask0.astype(np.uint8)
    if mask0.shape != depth.shape:
        mask0 = cv2.resize(
            mask0,
            (depth.shape[1], depth.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    mask_bool = mask0.astype(bool)
    masked_depth = np.where(mask_bool, depth, 0.0).astype(np.float32)
    valid_count = int(np.count_nonzero(masked_depth > 0))
    if valid_count == 0:
        raise RuntimeError(
            "object_a mask removed all valid depth pixels; cannot calibrate from fingertip region"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(exist_ok=True)
    np.save(output_path, masked_depth)
    return valid_count, int(mask_bool.sum())


STEPS = ["extract_frame", "molmopoint", "overlay", "sam2", "tapip3d",
         "calibrate", "gripper_pose", "contact", "base_transform",
         "sam_audio", "loudness", "assemble_pkl"]


def main():
    ap = argparse.ArgumentParser(description="Force-aware video generation pipeline")
    ap.add_argument(
        "capture_dir",
        help="folder with video.mp4, april_tag_image.png, and optional depth.npy or depth.png",
    )
    ap.add_argument("--object-b", required=True, help="description of object B")
    ap.add_argument("--object-a-point", type=float, nargs=2, metavar=("X", "Y"),
                    default=None,
                    help="explicit (x, y) pixel coordinate for object_a on the "
                         "first video frame. If provided, MolmoPoint is skipped "
                         "for object_a and this point is used directly.")
    ap.add_argument("--start-from", choices=STEPS, default=STEPS[0],
                    help=f"resume from this step: {STEPS}")
    ap.add_argument("--subsample-factor", type=int, default=6, help="TAPIP3D: keep every Nth frame")
    ap.add_argument("--grid-spacing", type=int, default=8, help="TAPIP3D: sample every Nth pixel in mask")
    ap.add_argument("--sam-audio-description",
                    help="text prompt for SAM-Audio (default: 'the sound of {object_a} and {object_b}')")
    ap.add_argument("--sam-audio-mask",
                    choices=["none", "object_a", "object_b", "gripper", "union"],
                    default="union",
                    help="which SAM2 mask to use for visual prompting in sam-audio. "
                         "'union' = object_a ∪ object_b ∪ gripper (default).")
    ap.add_argument("--vertical-tilt", action="store_true",
                    help="pass --vertical-tilt to calibrate_depth (fits a "
                         "v-linear offset so top-biased-far / bottom-biased-near "
                         "tilt in monocular depth is removed).")
    args = ap.parse_args()

    capture_dir = Path(args.capture_dir).resolve()
    video_path = str(capture_dir / "video.mp4")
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

    depth_path, depth_source, depth_png_path = resolve_calibration_depth_path(capture_dir, tracking_dir)
    log(f"calibration depth source: {depth_source} -> {depth_path}")
    intrinsics_json_path = resolve_intrinsics_json_path(capture_dir)
    intrinsics = load_intrinsics_json(intrinsics_json_path) if intrinsics_json_path is not None else None
    if intrinsics is not None:
        log(
            "calibration intrinsics: "
            f"{intrinsics_json_path} "
            f"(fx={intrinsics['fx']:.3f}, fy={intrinsics['fy']:.3f}, "
            f"cx={intrinsics['cx']:.3f}, cy={intrinsics['cy']:.3f})"
        )
    else:
        log("calibration intrinsics: using calibrate_depth.py defaults")

    april_tag_intrinsics_json_path = resolve_april_tag_intrinsics_json_path(capture_dir)
    april_tag_intrinsics = (
        load_intrinsics_json(april_tag_intrinsics_json_path)
        if april_tag_intrinsics_json_path is not None
        else None
    )
    if april_tag_intrinsics is not None:
        log(
            "AprilTag intrinsics: "
            f"{april_tag_intrinsics_json_path} "
            f"(fx={april_tag_intrinsics['fx']:.3f}, fy={april_tag_intrinsics['fy']:.3f}, "
            f"cx={april_tag_intrinsics['cx']:.3f}, cy={april_tag_intrinsics['cy']:.3f})"
        )
    else:
        log("AprilTag intrinsics: using apriltag_board_pose_dex.py defaults")

    # Paths
    first_frame = str(overlays_dir / "first_frame.png")
    overlay_path = str(overlays_dir / "points.png")
    mask_a_path = str(masks_dir / "object_a.npz")
    mask_b_path = str(masks_dir / "object_b.npz")
    # No gripper detection in this pipeline. Downstream steps originally
    # written for a gripper (step 8b extract trajectory, step 11 sam_audio
    # union) reuse object_a's mask — i.e. the fingertip mask tracks the
    # "end effector" for the hand.
    mask_gripper_path = mask_a_path
    gripper_box = None
    gripper_scores = []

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
        if args.object_a_point is not None:
            x, y = args.object_a_point
            # Match call_molmopoint's [conf, ?, x, y] format so downstream code
            # (overlay draw, sam2 prompt via pt[-2]/pt[-1]) keeps working.
            points_a = [[1.0, 0.0, x, y]]
            log(f"step 2: object_a point supplied via CLI: {points_a}")
        else:
            log(f"step 2: locating object_a='{OBJECT_A}'")
            points_a = call_molmopoint(first_frame, f"point to {OBJECT_A}")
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
            (OBJECT_A, points_a, (255, 64, 64)),    # red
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

        log(f"step 4: SAM2 segmentation for object_a='{OBJECT_A}'")
        sam2_a = call_sam2_per_point_union(video_path, xy_a, mask_a_path)
        log(f"  mask_a: {sam2_a['num_frames']} frames, {sam2_a['height']}x{sam2_a['width']}")

        log(f"step 4: SAM2 segmentation for object_b='{args.object_b}'")
        sam2_b = call_sam2_per_point_union(video_path, xy_b, mask_b_path)
        log(f"  mask_b: {sam2_b['num_frames']} frames, {sam2_b['height']}x{sam2_b['width']}")
    else:
        log("step 4: skipped (sam2)")
    timings["sam2"] = time.time() - t0

    # --- Step 6: TAPIP3D point tracking ---
    t0 = time.time()
    tracking_path = str(tracking_dir / "result.npz")
    if start <= STEPS.index("tapip3d"):
        # Collect all available mask paths
        mask_paths_for_tracking = [p for p in [mask_a_path, mask_b_path, mask_gripper_path] if p]
        log(f"step 6: TAPIP3D tracking ({len(mask_paths_for_tracking)} masks, subsample={args.subsample_factor})")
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
    object_a_calibration_depth_path = str(tracking_dir / "object_a_depth_meters.npy")
    if start <= STEPS.index("calibrate"):
        if depth_source == "input_depth_png":
            log("step 7a: converting input depth.png to metric depth .npy")
            cmd = [
                "python", str(CONVERT_DEPTH_PNG_TO_METERS),
                "--input-png", depth_png_path,
                "--output-npy", depth_path,
            ]
            result_proc = subprocess.run(cmd, text=True)
            if result_proc.returncode != 0:
                raise RuntimeError(f"convert_depth_png_to_meters failed (exit {result_proc.returncode})")
        elif depth_source == "input_depth_npy":
            log("step 7a: using input depth.npy as metric depth")
        else:
            log("step 7a: generating sparse AprilTag depth from first video frame")
            cmd = [
                "python", str(REPO_DIR / "apriltag_depth_map.py"),
                first_frame,
                "--output", depth_path,
            ]
            result_proc = subprocess.run(cmd, capture_output=True, text=True)
            if result_proc.stderr:
                for line in result_proc.stderr.strip().split('\n'):
                    print(f"  [apriltag_depth] {line}", flush=True)
            if result_proc.returncode != 0:
                raise RuntimeError(f"apriltag_depth_map failed (exit {result_proc.returncode})")

        valid_depth_count, mask_pixel_count = write_object_a_masked_depth(
            depth_path,
            mask_a_path,
            object_a_calibration_depth_path,
        )
        log(
            "step 7a: object_a-only calibration depth -> "
            f"{object_a_calibration_depth_path} "
            f"({valid_depth_count} valid depth pixels, {mask_pixel_count} mask pixels)"
        )

        calibration_intrinsics = intrinsics
        if intrinsics is not None:
            depth_shape_path = depth_png_path if depth_source == "input_depth_png" else depth_path
            depth_hw = read_depth_hw(depth_shape_path)
            calibration_intrinsics = scale_intrinsics_to_depth_shape(intrinsics, depth_hw)
            if (
                intrinsics.get("width") != calibration_intrinsics.get("width")
                or intrinsics.get("height") != calibration_intrinsics.get("height")
            ):
                log(
                    "step 7b: scaled intrinsics to depth shape "
                    f"{calibration_intrinsics['width']}x{calibration_intrinsics['height']}"
                )

        log("step 7b: depth calibration")
        cmd = [
            "python", str(REPO_DIR / "calibrate_depth.py"),
            "--result", tracking_path,
            "--depth-gt", object_a_calibration_depth_path,
            "--output", calibrated_path,
            "--vis-output", depth_cal_vis,
            "--max-depth", "1.0",
            "--median-scale-only",
        ]
        if calibration_intrinsics is not None:
            cmd.extend([
                "--fx", str(calibration_intrinsics["fx"]),
                "--fy", str(calibration_intrinsics["fy"]),
                "--cx", str(calibration_intrinsics["cx"]),
                "--cy", str(calibration_intrinsics["cy"]),
            ])
        if args.vertical_tilt:
            log("step 7b: --vertical-tilt ignored because median scale-only calibration is enabled")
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
            "python", str(REPO_DIR / "apriltag_board_pose_dex.py"),
            apriltag_image,
        ]
        if april_tag_intrinsics is not None:
            april_tag_hw = read_depth_hw(apriltag_image)
            april_tag_intrinsics_scaled = scale_intrinsics_to_depth_shape(
                april_tag_intrinsics,
                april_tag_hw,
            )
            if (
                april_tag_intrinsics.get("width") != april_tag_intrinsics_scaled.get("width")
                or april_tag_intrinsics.get("height") != april_tag_intrinsics_scaled.get("height")
            ):
                log(
                    "step 8a: scaled AprilTag intrinsics to image shape "
                    f"{april_tag_intrinsics_scaled['width']}x{april_tag_intrinsics_scaled['height']}"
                )
            cmd.extend([
                "--fx", str(april_tag_intrinsics_scaled["fx"]),
                "--fy", str(april_tag_intrinsics_scaled["fy"]),
                "--cx", str(april_tag_intrinsics_scaled["cx"]),
                "--cy", str(april_tag_intrinsics_scaled["cy"]),
            ])
        result_proc = subprocess.run(cmd, capture_output=True, text=True)
        if result_proc.stderr:
            for line in result_proc.stderr.strip().split('\n'):
                print(f"  [apriltag] {line}", flush=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"apriltag_board_pose_dex failed (exit {result_proc.returncode})")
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
    if start <= STEPS.index("contact"):
        log("step 9: contact detection (A <-> B)")
        cmd = [
            "python", str(REPO_DIR / "detect_contact.py"),
            "--calibrated", calibrated_path,
            "--mask-a", mask_a_path,
            "--mask-b", mask_b_path,
            "--video", video_path,
            "--output", contact_path,
            "--overlay-output", contact_overlay,
            "--plot-output", contact_plot,
            "--subsample-factor", str(args.subsample_factor),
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
        result_proc = subprocess.run(cmd, text=True)
        if result_proc.returncode != 0:
            raise RuntimeError(f"transform_to_base failed (exit {result_proc.returncode})")
    else:
        log("step 10: skipped (base_transform)")
    timings["base_transform"] = time.time() - t0

    # --- Step 11: SAM-Audio separation ---
    t0 = time.time()
    audio_dir = capture_dir / "audio"
    sam_audio_target = str(audio_dir / "video_target.wav")
    sam_audio_residual = str(audio_dir / "video_residual.wav")
    sam_audio_description = args.sam_audio_description or \
        f"the sound of {OBJECT_A} and {args.object_b}"
    union_mask_path = str(masks_dir / "sam_audio_union.npz")
    if not USE_SAM_AUDIO:
        log("step 11: skipped (USE_SAM_AUDIO=False; loudness will use full video audio)")
        sam_audio_target = None
        sam_audio_residual = None
    elif start <= STEPS.index("sam_audio"):
        audio_dir.mkdir(exist_ok=True)

        # sam-audio server is started by start_servers.sh and kept running.
        # Fail loud if the port isn't open.
        if not _port_open("127.0.0.1", 8766):
            raise RuntimeError(
                "sam-audio server not reachable on 127.0.0.1:8766. "
                "Start it via: bash start_servers.sh")
        log("step 11: sam-audio server reachable on :8766")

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

        log(f"step 11: SAM-Audio separation (desc='{sam_audio_description}', "
            f"mask={args.sam_audio_mask})")
        sa_result = call_sam_audio(
            video_path=video_path,
            description=sam_audio_description,
            mask_path=sam_audio_mask_path,
            output_dir=str(audio_dir),
        )
        sam_audio_target = sa_result["target_path"]
        sam_audio_residual = sa_result["residual_path"]
        log(f"  target   -> {sam_audio_target}")
        log(f"  residual -> {sam_audio_residual}")
        # Leaves sam-audio running; it is managed externally.
    else:
        log("step 11: skipped (sam_audio)")
    timings["sam_audio"] = time.time() - t0

    # --- Step 12: Loudness analysis ---
    # When USE_SAM_AUDIO is True, analyze the separated target wav.
    # When False, analyze the original video's full audio track.
    t0 = time.time()
    loudness_path = str(audio_dir / "loudness.npz")
    loudness_plot = str(overlays_dir / "loudness.png")
    loudness_source = sam_audio_target if USE_SAM_AUDIO else video_path
    if start <= STEPS.index("loudness"):
        audio_dir.mkdir(exist_ok=True)
        log(f"step 12: loudness analysis on "
            f"{'SAM-Audio target' if USE_SAM_AUDIO else 'original video audio'}")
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
    else:
        log("step 12: skipped (loudness)")
    timings["loudness"] = time.time() - t0

    # --- Step 13: Assemble final PKL ---
    t0 = time.time()
    pkl_path = str(capture_dir / "pipeline_outputs.pkl")
    if start <= STEPS.index("assemble_pkl"):
        log("step 13: assembling final PKL")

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
            "sam_audio_enabled": USE_SAM_AUDIO,
            "frame_step": subsample,
            "fps": video_fps,
            "audio_source_duration_sec": video_duration,
            "time_alignment": "uniform_over_audio_source_video_duration",
            "num_frames": T_track,
            "loudness_method": "pyloudnorm_integrated_loudness_lufs",
            "linear_min_lufs": -70.0,
            "frames": frames_list,
        }
        if USE_SAM_AUDIO:
            pkl_data["sam_audio_target_wav"] = sam_audio_target
            pkl_data["sam_audio_description"] = sam_audio_description
            pkl_data["sam_audio_mask_choice"] = args.sam_audio_mask

        with open(pkl_path, "wb") as f:
            pickle.dump(pkl_data, f)
        log(f"  PKL saved -> {pkl_path}")
    else:
        log("step 13: skipped (assemble_pkl)")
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
        "depth_source": depth_source,
        "depth_png_path": depth_png_path,
        "calibration_depth_path": object_a_calibration_depth_path,
        "calibration_depth_mask": mask_a_path,
        "intrinsics_json_path": str(intrinsics_json_path) if intrinsics_json_path is not None else None,
        "intrinsics": intrinsics,
        "april_tag_intrinsics_json_path": (
            str(april_tag_intrinsics_json_path)
            if april_tag_intrinsics_json_path is not None
            else None
        ),
        "april_tag_intrinsics": april_tag_intrinsics,
        "apriltag_image": apriltag_image,
        "first_frame": first_frame,
        "points_overlay": overlay_path,
        "object_a": {"description": OBJECT_A, "points": points_a, "mask_path": mask_a_path},
        "object_b": {"description": args.object_b, "points": points_b, "mask_path": mask_b_path},
        "tracking": {"path": tracking_path, "calibrated_path": calibrated_path, "subsample_factor": args.subsample_factor},
        "gripper_trajectory": {"camera_frame": gripper_traj_path, "base_frame": gripper_base_path},
        "T_robot_camera": t_robot_camera_json,
        "contact": {"path": contact_path},
        "loudness": {"path": loudness_path, "plot": loudness_plot, "source": loudness_source},
        "pipeline_pkl": pkl_path,
        "timings": {k: round(v, 1) for k, v in timings.items()},
        "total_time": round(total, 1),
    }
    if USE_SAM_AUDIO:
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

Input folder must contain: video.mp4 and april_tag_image.png.
Optional depth input:
    depth.npy  — metric depth in meters, used directly
    depth.png  — grayscale depth converted as black=3m, white=0m
Depth files, intrinsics.json, and april_tag_intrinsics.json may be in the
capture folder, input/, or step1_inputs/.
If neither exists, the hand pipeline generates sparse apriltag_depth.npy.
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



    /home/guanhuaji/miniconda3/bin/python /home/guanhuaji/force-aware-video-generation/pipeline_hand.py \
    /home/guanhuaji/force-aware-video-generation/send3 \
    --object-b "screen" \
    --vertical-tilt
"""
