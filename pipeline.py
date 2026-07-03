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
import atexit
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

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


MOLMOPOINT_URL = "http://127.0.0.1:8765/infer"
MOLMOPOINT_SHUTDOWN_URL = "http://127.0.0.1:8765/shutdown"
SAM_AUDIO_URL = "http://127.0.0.1:8766/separate"
SAM_AUDIO_SHUTDOWN_URL = "http://127.0.0.1:8766/shutdown"
SAM2_URL = "http://127.0.0.1:8767/segment"

def _resolve_envs_root():
    """Best-effort location of the conda envs directory.

    Order: $ENVS_ROOT override, first entry of $CONDA_ENVS_DIRS, the envs dir of
    the active conda install ($CONDA_PREFIX), then a /home/envs fallback.
    """
    override = os.environ.get("ENVS_ROOT")
    if override:
        return Path(override)
    envs_dirs = os.environ.get("CONDA_ENVS_DIRS", "")
    first = next((p for p in envs_dirs.split(os.pathsep) if p.strip()), "")
    if first:
        return Path(first)
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        p = Path(prefix)
        # Running inside a named env (.../envs/<name>) -> envs root is the parent.
        if p.parent.name == "envs":
            return p.parent
        # Otherwise treat the prefix as the base install (.../<conda>/envs).
        if (p / "envs").is_dir():
            return p / "envs"
    return Path("/home/envs")


ENVS_ROOT = _resolve_envs_root()
SAM_AUDIO_PY = ENVS_ROOT / "sam-audio" / "bin" / "python"
SAM_AUDIO_SERVER = REPO_DIR / "sam_audio_server.py"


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


def spawn_sam_audio_server():
    """Spawn sam_audio_server.py as a subprocess (non-blocking). Returns the
    Popen handle, or None if a server is already listening on 8766. Registers
    an atexit hook to kill it if the pipeline crashes. Does NOT wait for the
    model to finish loading — call wait_sam_audio_ready() before hitting it."""
    if _port_open("127.0.0.1", 8766):
        log("  sam-audio already running on :8766 — reusing")
        return None
    if not SAM_AUDIO_PY.is_file():
        raise FileNotFoundError(f"sam-audio python not found: {SAM_AUDIO_PY}")
    log(f"  spawning sam-audio server ({SAM_AUDIO_PY}), loading in background ...")
    proc = subprocess.Popen(
        [str(SAM_AUDIO_PY), str(SAM_AUDIO_SERVER)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    def _kill_on_exit():
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
    atexit.register(_kill_on_exit)
    return proc


def wait_sam_audio_ready(proc=None, timeout=600):
    """Block until port 8766 accepts connections, or proc has exited, or timeout."""
    if _port_open("127.0.0.1", 8766):
        log("  sam-audio already ready")
        return
    t0 = time.time()
    deadline = t0 + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"sam-audio exited during startup (code {proc.returncode})")
        if _port_open("127.0.0.1", 8766):
            log(f"  sam-audio ready on :8766 (after {int(time.time() - t0)}s wait)")
            return
        time.sleep(2)
    raise TimeoutError(f"sam-audio did not become ready within {timeout}s")


def launch_sam_audio_server(timeout=600):
    """Backward-compatible helper: spawn + block until ready."""
    proc = spawn_sam_audio_server()
    wait_sam_audio_ready(proc, timeout=timeout)
    return proc


def extract_first_frame(video_path, output_path):
    """Extract the first frame from a video."""
    frame = iio.imread(video_path, index=0, plugin="pyav")
    Image.fromarray(frame).save(output_path)
    log(f"first frame -> {output_path}")
    return output_path


def truncate_video(input_path, output_path):
    """Drop the first video frame and the matching 1/fps slice of audio.

    Re-encodes video (h264) and audio (aac). Note: depth.npy is NOT touched
    here — it was captured aligned to the *original* frame 0, so after this
    truncation the calibrate_depth step will compare depth.npy against what
    used to be frame 1 of the original video.
    """
    import av
    in_c = av.open(input_path)
    in_v = in_c.streams.video[0]
    fps = in_v.average_rate
    fps_f = float(fps)
    audio_skip_sec = 1.0 / fps_f
    has_audio = len(in_c.streams.audio) > 0

    out_c = av.open(output_path, mode="w")
    out_v = out_c.add_stream("h264", rate=fps)
    out_v.width = in_v.codec_context.width
    out_v.height = in_v.codec_context.height
    out_v.pix_fmt = "yuv420p"

    out_a = None
    in_a = None
    if has_audio:
        in_a = in_c.streams.audio[0]
        out_a = out_c.add_stream("aac", rate=in_a.codec_context.sample_rate)
        out_a.layout = in_a.codec_context.layout

    n_in = 0
    n_out = 0
    for i, frame in enumerate(in_c.decode(in_v)):
        n_in += 1
        if i == 0:
            continue
        frame.pts = None
        for pkt in out_v.encode(frame):
            out_c.mux(pkt)
        n_out += 1
    for pkt in out_v.encode():
        out_c.mux(pkt)
    in_c.close()

    if has_audio:
        in_c2 = av.open(input_path)
        in_a2 = in_c2.streams.audio[0]
        for frame in in_c2.decode(in_a2):
            if frame.pts is None:
                continue
            t_sec = float(frame.pts * in_a2.time_base)
            if t_sec < audio_skip_sec:
                continue
            frame.pts = None
            for pkt in out_a.encode(frame):
                out_c.mux(pkt)
        for pkt in out_a.encode():
            out_c.mux(pkt)
        in_c2.close()

    out_c.close()
    log(f"truncated video: {n_in} -> {n_out} frames "
        f"(dropped frame 0, audio offset by {audio_skip_sec*1000:.1f} ms) -> {output_path}")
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


STEPS = ["extract_frame", "molmopoint", "overlay", "sam2", "gripper", "tapip3d",
         "calibrate", "gripper_pose", "contact", "base_transform",
         "sam_audio", "loudness", "assemble_pkl"]


def main():
    ap = argparse.ArgumentParser(description="Force-aware video generation pipeline")
    ap.add_argument("capture_dir", help="folder with video.mp4, depth.npy, april_tag_image.png")
    ap.add_argument("--object-a", required=True, help="description of object A")
    ap.add_argument("--object-b", required=True, help="description of object B")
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
    ap.add_argument("--skip-sam-audio", action="store_true",
                    help="skip SAM-Audio separation (step 11; no server on :8766 "
                         "needed). Loudness (step 12) is then computed on the "
                         "original video audio track instead of the separated "
                         "target, and the final PKL is still produced.")
    ap.add_argument("--vertical-tilt", action="store_true",
                    help="pass --vertical-tilt to calibrate_depth (fits a "
                         "v-linear offset so top-biased-far / bottom-biased-near "
                         "tilt in monocular depth is removed).")
    args = ap.parse_args()

    capture_dir = Path(args.capture_dir).resolve()
    raw_video_path = str(capture_dir / "video.mp4")
    truncated_video_path = str(capture_dir / "video_truncated.mp4")

    if not Path(truncated_video_path).exists():
        log(f"truncating {raw_video_path} (dropping frame 0)")
        truncate_video(raw_video_path, truncated_video_path)
    else:
        log(f"truncated video already exists, reusing: {truncated_video_path}")

    video_path = truncated_video_path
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

    # molmopoint is no longer needed after step 2 — shut it down to free
    # GPU VRAM for TAPIP3D. shutdown_server is a no-op if molmopoint
    # isn't running (e.g. resume past step 2). sam-audio is assumed to
    # be kept running externally on :8766 and is NOT managed here.
    if start <= STEPS.index("molmopoint"):
        log("shutting down molmopoint to free VRAM")
        shutdown_server(MOLMOPOINT_SHUTDOWN_URL, "molmopoint", wait_port=8765)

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

    # --- Step 7: Depth calibration ---
    t0 = time.time()
    calibrated_path = str(tracking_dir / "calibrated_result.npz")
    depth_cal_vis = str(overlays_dir / "depth_calibration.png")
    if start <= STEPS.index("calibrate"):
        log("step 7: depth calibration")
        cmd = [
            "python", str(REPO_DIR / "calibrate_depth.py"),
            "--result", tracking_path,
            "--depth-gt", depth_path,
            "--output", calibrated_path,
            "--vis-output", depth_cal_vis,
            "--max-depth", "1.0",
        ]
        if args.vertical_tilt:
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
        f"the sound of {args.object_a} and {args.object_b}"
    union_mask_path = str(masks_dir / "sam_audio_union.npz")
    if args.skip_sam_audio:
        log("step 11: skipped (--skip-sam-audio); loudness will use the "
            "original video audio track")
        sam_audio_target = ""
        sam_audio_residual = ""
    elif start <= STEPS.index("sam_audio"):
        audio_dir.mkdir(exist_ok=True)

        # sam-audio is assumed to be kept running externally on :8766.
        # Check it's reachable so we fail loud if it isn't.
        if not _port_open("127.0.0.1", 8766):
            raise RuntimeError(
                "sam-audio server not reachable on 127.0.0.1:8766. "
                "Start it manually, e.g.: "
                f"conda run -n sam-audio python {SAM_AUDIO_SERVER}")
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

    # --- Step 12: Loudness analysis (SAM-Audio target, or original audio) ---
    t0 = time.time()
    loudness_path = str(audio_dir / "loudness.npz")
    loudness_plot = str(overlays_dir / "loudness.png")
    loudness_source = sam_audio_target or video_path
    if start <= STEPS.index("loudness"):
        audio_dir.mkdir(exist_ok=True)
        log("step 12: loudness analysis on "
            + ("SAM-Audio target" if sam_audio_target else "original video audio"))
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
            "sam_audio_target_wav": sam_audio_target,
            "sam_audio_description": sam_audio_description,
            "sam_audio_mask_choice": args.sam_audio_mask,
            "frame_step": subsample,
            "fps": video_fps,
            "audio_source_duration_sec": video_duration,
            "time_alignment": "uniform_over_audio_source_video_duration",
            "num_frames": T_track,
            "loudness_method": "pyloudnorm_integrated_loudness_lufs",
            "linear_min_lufs": -70.0,
            "frames": frames_list,
        }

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
        "sam_audio": {"target": sam_audio_target, "residual": sam_audio_residual,
                      "description": sam_audio_description, "mask_choice": args.sam_audio_mask},
        "loudness": {"path": loudness_path, "plot": loudness_plot, "source": loudness_source},
        "pipeline_pkl": pkl_path,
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
"""
