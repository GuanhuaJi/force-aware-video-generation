"""The pipeline steps as an artifact DAG, plus the driver that runs them.

Collaboration model (this replaces the old servers + subprocess zoo):

  * Steps that live in the base env call favg.native.* functions in-process.
  * Steps that need a foreign conda env call model workers through ctx.pool
    (favg/pool.py) — child processes speaking one stdio-JSON protocol,
    spawned on demand, GPU-heavy ones never resident together.
  * All data between steps flows through files in the capture folder
    (favg/layout.py). A step is skipped when its outputs already exist,
    so re-runs only redo what's missing — delete an artifact (or use
    --from STEP / --force) to recompute.

Batch mode runs stage-major: each step over all captures before the next
step, so every model is loaded exactly once per batch.
"""

import json
import pickle
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from favg import config, log
from favg.layout import CaptureLayout
from favg.media import (draw_boxes_overlay, draw_points_overlay,
                        extract_first_frame, truncate_video,
                        video_fps_and_duration)
from favg.native import (analyze_loudness, apriltag_pose, calibrate_depth,
                         detect_contact, extract_gripper_trajectory,
                         transform_to_base)


@dataclass
class Ctx:
    args: object
    layout: CaptureLayout
    pool: object                  # favg.pool.WorkerPool
    timings: dict = field(default_factory=dict)


# --- artifact readers (steps communicate through these files) ----------------

def read_points(lay):
    """{'object_a': {'description', 'points'}, 'object_b': {...}} from step 2."""
    return json.loads(lay.points_json.read_text())


def read_gripper(lay):
    """{'boxes': [...], 'scores': [...]} from step 5."""
    return json.loads(lay.gripper_boxes.read_text())


def gripper_mask_path(lay):
    """Gripper mask path, or None when step 5 found no gripper."""
    if lay.gripper_boxes.exists() and not read_gripper(lay)["boxes"]:
        return None
    return lay.mask_gripper if lay.mask_gripper.exists() else None


# --- steps -------------------------------------------------------------------

def step_truncate(ctx):
    truncate_video(ctx.layout.raw_video, ctx.layout.video)


def step_extract_frame(ctx):
    extract_first_frame(ctx.layout.video, ctx.layout.first_frame)


def step_molmopoint(ctx):
    lay, args = ctx.layout, ctx.args
    points = {}
    for key, desc in [("object_a", args.object_a), ("object_b", args.object_b)]:
        log(f"locating {key}='{desc}'")
        r = ctx.pool.call("molmopoint", "point",
                          image_path=str(lay.first_frame),
                          prompt=f"point to {desc}")
        log(f"  {key} points: {r['points']}")
        points[key] = {"description": desc, "points": r["points"]}
    lay.points_json.write_text(json.dumps(points, indent=2))


def step_overlay(ctx):
    points = read_points(ctx.layout)
    draw_points_overlay(ctx.layout.first_frame, [
        (points["object_a"]["description"], points["object_a"]["points"], (255, 64, 64)),
        (points["object_b"]["description"], points["object_b"]["points"], (64, 128, 255)),
    ], ctx.layout.points_overlay)


def step_sam2(ctx):
    lay = ctx.layout
    points = read_points(lay)
    for key, mask_path in [("object_a", lay.mask_a), ("object_b", lay.mask_b)]:
        xy = [[pt[-2], pt[-1]] for pt in points[key]["points"]]
        log(f"SAM2 segmentation for {key}='{points[key]['description']}'")
        r = ctx.pool.call("sam2", "segment",
                          video_path=str(lay.video), output_path=str(mask_path),
                          points=xy)
        log(f"  mask: {r['num_frames']} frames, {r['height']}x{r['width']}")


def step_gripper(ctx):
    lay = ctx.layout
    log("detecting gripper")
    r = ctx.pool.call("gripper", "detect", image_path=str(lay.first_frame))
    lay.gripper_boxes.write_text(json.dumps(r, indent=2))
    if not r["boxes"]:
        log("  WARNING: no gripper detected!")
        return
    box = r["boxes"][0]
    log(f"  gripper box: {box} (score={r['scores'][0]:.3f})")
    draw_boxes_overlay(lay.first_frame, r["boxes"], r["scores"], "gripper",
                       lay.gripper_overlay)

    log("SAM2 segmentation for gripper")
    s = ctx.pool.call("sam2", "segment",
                      video_path=str(lay.video), output_path=str(lay.mask_gripper),
                      box=box)
    log(f"  mask: {s['num_frames']} frames, {s['height']}x{s['width']}")


def step_tapip3d(ctx):
    lay, args = ctx.layout, ctx.args
    masks = [str(lay.mask_a), str(lay.mask_b)]
    gm = gripper_mask_path(lay)
    if gm:
        masks.append(str(gm))
    log(f"TAPIP3D tracking ({len(masks)} masks, subsample={args.subsample_factor})")
    r = ctx.pool.call("tapip3d", "track",
                      video_path=str(lay.video), mask_paths=masks,
                      output_path=str(lay.tracking),
                      subsample_factor=args.subsample_factor,
                      grid_spacing=args.grid_spacing)
    log(f"  tracking result -> {r['output_path']} ({r['num_queries']} queries)")


def step_calibrate(ctx):
    lay = ctx.layout
    log("depth calibration")
    calibrate_depth.run(
        result=str(lay.tracking), depth_gt=str(lay.depth),
        output=str(lay.calibrated), vis_output=str(lay.depth_calib_vis),
        max_depth=config.DEPTH_CALIB_MAX_DEPTH_M,
        vertical_tilt=ctx.args.vertical_tilt)


def step_gripper_pose(ctx):
    lay = ctx.layout
    if lay.t_robot_camera.exists():
        # Calibration can be provided manually (e.g. when the raw AprilTag
        # image doesn't detect) — respect an existing T_robot_camera.json.
        log(f"using existing {lay.t_robot_camera}")
    else:
        log("AprilTag camera-to-base calibration")
        apriltag_pose.run(image=str(lay.apriltag_image),
                          output_json=str(lay.t_robot_camera))
        log(f"  T_robot_camera -> {lay.t_robot_camera}")

    gm = gripper_mask_path(lay)
    if gm is None:
        raise RuntimeError("no gripper mask (step 'gripper' found no gripper) — "
                           "cannot extract gripper trajectory")
    log("gripper trajectory (camera frame)")
    extract_gripper_trajectory.run(
        calibrated=str(lay.calibrated), original=str(lay.tracking),
        gripper_mask=str(gm), video=str(lay.video),
        output=str(lay.gripper_traj), vis_output=str(lay.gripper_traj_vis),
        overlay_output=str(lay.gripper_pose_mp4),
        subsample_factor=ctx.args.subsample_factor)


def step_contact(ctx):
    lay = ctx.layout
    log("contact detection (A <-> B)")
    detect_contact.run(
        calibrated=str(lay.calibrated), mask_a=str(lay.mask_a),
        mask_b=str(lay.mask_b), video=str(lay.video),
        output=str(lay.contact), overlay_output=str(lay.contact_mp4),
        subsample_factor=ctx.args.subsample_factor)


def step_base_transform(ctx):
    lay = ctx.layout
    log("transform to base frame (trajectory + contact normals)")
    transform_to_base.run(
        trajectory=str(lay.gripper_traj), contact=str(lay.contact),
        t_robot_camera=str(lay.t_robot_camera),
        output=str(lay.gripper_traj_base), vis_output=str(lay.gripper_base_vis))


def sam_audio_description(ctx):
    return ctx.args.sam_audio_description or \
        f"the sound of {ctx.args.object_a} and {ctx.args.object_b}"


def resolve_sam_audio_mask(ctx):
    """Which SAM2 mask (if any) guides the SAM-Audio separation."""
    lay, choice = ctx.layout, ctx.args.sam_audio_mask
    if choice == "none":
        return ""
    if choice == "object_a":
        return str(lay.mask_a)
    if choice == "object_b":
        return str(lay.mask_b)
    if choice == "gripper":
        gm = gripper_mask_path(lay)
        return str(gm) if gm else ""
    if choice == "union":
        # object_a ∪ object_b ∪ gripper (only include gripper if detected)
        parts = [lay.mask_a, lay.mask_b]
        gm = gripper_mask_path(lay)
        if gm:
            parts.append(gm)
        union = None
        for p in parts:
            m = np.load(p)["mask"]
            union = m if union is None else np.logical_or(union, m)
        np.savez(lay.sam_audio_union_mask, mask=union)
        log(f"  union mask -> {lay.sam_audio_union_mask} "
            f"({union.sum()} True pixels over {union.shape})")
        return str(lay.sam_audio_union_mask)
    raise ValueError(f"unknown sam-audio-mask choice: {choice}")


def skip_sam_audio(ctx):
    if ctx.args.skip_sam_audio:
        return "--skip-sam-audio; loudness will use the original video audio track"
    return None


def step_sam_audio(ctx):
    lay = ctx.layout
    lay.audio_dir.mkdir(exist_ok=True)
    mask_path = resolve_sam_audio_mask(ctx)
    log(f"SAM-Audio separation (desc='{sam_audio_description(ctx)}', "
        f"mask={ctx.args.sam_audio_mask})")
    r = ctx.pool.call("sam_audio", "separate",
                      video_path=str(lay.video),
                      description=sam_audio_description(ctx),
                      target_path=str(lay.sam_audio_target),
                      residual_path=str(lay.sam_audio_residual),
                      mask_path=mask_path)
    log(f"  target   -> {r['target_path']}")
    log(f"  residual -> {r['residual_path']}")


def loudness_source(ctx):
    lay = ctx.layout
    if ctx.args.skip_sam_audio:
        return str(lay.video)
    return str(lay.sam_audio_target)


def step_loudness(ctx):
    lay = ctx.layout
    lay.audio_dir.mkdir(exist_ok=True)
    src = loudness_source(ctx)
    log("loudness analysis on "
        + ("original video audio" if ctx.args.skip_sam_audio else "SAM-Audio target"))
    # analyze_loudness reads via PyAV, which accepts .wav and .mp4 alike.
    analyze_loudness.run(video=src, output=str(lay.loudness),
                         plot=str(lay.loudness_plot))


def step_assemble_pkl(ctx):
    lay, args = ctx.layout, ctx.args
    log("assembling final PKL")

    traj_base = np.load(lay.gripper_traj_base)
    poses_rel = relative_poses(traj_base["rotations"], traj_base["translations"])
    T_track = len(poses_rel)

    contact_data = np.load(lay.contact)
    contact_pair_counts = contact_data["contact_pair_counts"]
    contact_mean_dists = contact_data.get("contact_mean_distances")

    loud_data = np.load(lay.loudness)
    video_fps, video_duration = video_fps_and_duration(lay.video)
    lufs_aligned, linear_aligned = align_loudness(
        loud_data["lufs"], loud_data["linear"], float(loud_data["fps"]),
        T_track, args.subsample_factor, video_fps)

    frames_list = []
    for t in range(T_track):
        frame_dict = {
            "frame_index": t,
            "time_sec": float(t * args.subsample_factor / video_fps),
            "pose_matrix_4x4_base_rel_to_frame0": poses_rel[t],
            "raw_forces_before_gating": [],
            "original_audio_lufs": float(lufs_aligned[t]),
            "original_audio_linear_loudness": float(linear_aligned[t]),
        }
        if traj_base["contact_flags"][t]:
            n_pairs = int(contact_pair_counts[t])
            mean_dist = float(contact_mean_dists[t]) if contact_mean_dists is not None else 0.0
            frame_dict["raw_forces_before_gating"] = [{
                "center_xyz_base": traj_base["contact_centers"][t].astype(np.float64),
                "direction_xyz_base": traj_base["contact_normals"][t].astype(np.float64),
                "num_pairs": n_pairs,
                "mean_pair_distance_m": mean_dist,
                "importance_score": float(n_pairs * config.IMPORTANCE_PER_PAIR),
            }]
        frames_list.append(frame_dict)

    pkl_data = {
        "pose_base_source": str(lay.gripper_traj_base),
        "force_base_source": str(lay.contact),
        "original_audio_loudness_source": str(lay.loudness),
        "audio_source_video": str(lay.video),
        "sam_audio_target_wav": "" if args.skip_sam_audio else str(lay.sam_audio_target),
        "sam_audio_description": sam_audio_description(ctx),
        "sam_audio_mask_choice": args.sam_audio_mask,
        "frame_step": args.subsample_factor,
        "fps": video_fps,
        "audio_source_duration_sec": video_duration,
        "time_alignment": "uniform_over_audio_source_video_duration",
        "num_frames": T_track,
        "loudness_method": "pyloudnorm_integrated_loudness_lufs",
        "linear_min_lufs": config.LINEAR_MIN_LUFS,
        "frames": frames_list,
    }
    with open(lay.pkl, "wb") as f:
        pickle.dump(pkl_data, f)
    log(f"  PKL saved -> {lay.pkl}")


# --- pure helpers (unit-testable) --------------------------------------------

def relative_poses(rotations, translations):
    """(T,3,3) + (T,3) -> (T,4,4) poses relative to frame 0."""
    T = len(rotations)
    poses = np.zeros((T, 4, 4), dtype=np.float32)
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = translations
    poses[:, 3, 3] = 1.0
    T0_inv = np.linalg.inv(poses[0])
    return np.array([T0_inv @ poses[i] for i in range(T)], dtype=np.float32)


def align_loudness(lufs_all, linear_all, audio_fps, n_frames, subsample, video_fps):
    """Map per-audio-frame loudness onto tracking frames (time-based, since
    video fps != audio fps)."""
    lufs = np.full(n_frames, np.nan)
    linear = np.full(n_frames, 1.0)
    for t in range(n_frames):
        time_sec = t * subsample / video_fps
        idx = int(round(time_sec * audio_fps))
        if idx < len(lufs_all):
            lufs[t] = lufs_all[idx]
            linear[t] = linear_all[idx]
    return lufs, linear


# --- registry ----------------------------------------------------------------

@dataclass
class Step:
    name: str
    run: Callable                      # fn(ctx)
    outputs: Callable                  # fn(layout) -> [Path, ...] (skip when all exist)
    skip: Optional[Callable] = None    # fn(ctx) -> reason string for unconditional skip


STEPS = [
    Step("truncate", step_truncate, lambda l: [l.video]),
    Step("extract_frame", step_extract_frame, lambda l: [l.first_frame]),
    Step("molmopoint", step_molmopoint, lambda l: [l.points_json]),
    Step("overlay", step_overlay, lambda l: [l.points_overlay]),
    Step("sam2", step_sam2, lambda l: [l.mask_a, l.mask_b]),
    Step("gripper", step_gripper, lambda l: [l.gripper_boxes]),
    Step("tapip3d", step_tapip3d, lambda l: [l.tracking]),
    Step("calibrate", step_calibrate, lambda l: [l.calibrated]),
    Step("gripper_pose", step_gripper_pose, lambda l: [l.t_robot_camera, l.gripper_traj]),
    Step("contact", step_contact, lambda l: [l.contact]),
    Step("base_transform", step_base_transform, lambda l: [l.gripper_traj_base]),
    Step("sam_audio", step_sam_audio, lambda l: [l.sam_audio_target],
         skip=skip_sam_audio),
    Step("loudness", step_loudness, lambda l: [l.loudness]),
    Step("assemble_pkl", step_assemble_pkl, lambda l: [l.pkl]),
]

STEP_NAMES = [s.name for s in STEPS]


# --- driver ------------------------------------------------------------------

def run_step(step, ctx, forced):
    """Run one step for one capture, honoring skips. Records timing."""
    lay = ctx.layout
    t0 = time.time()
    reason = step.skip(ctx) if step.skip else None
    outs = step.outputs(lay)
    if reason:
        log(f"[{lay.root.name}] {step.name}: skipped ({reason})")
    elif not forced and outs and all(p.exists() for p in outs):
        log(f"[{lay.root.name}] {step.name}: skipped (outputs exist)")
    else:
        log(f"[{lay.root.name}] {step.name}: running")
        step.run(ctx)
    ctx.timings[step.name] = time.time() - t0


def run_pipeline(ctxs, force_from=None, force_all=False):
    """Run all steps over all captures, stage-major (step k for every capture
    before step k+1), so each model worker is loaded once per batch."""
    force_idx = STEP_NAMES.index(force_from) if force_from else None
    t0 = time.time()
    for i, step in enumerate(STEPS):
        forced = force_all or (force_idx is not None and i >= force_idx)
        for ctx in ctxs:
            run_step(step, ctx, forced)
    total = time.time() - t0

    for ctx in ctxs:
        log(f"--- {ctx.layout.root.name} timings ---")
        for name, dt in ctx.timings.items():
            if dt > 0.05:
                log(f"  {name}: {dt:.1f}s")
        write_result(ctx)
    log(f"total: {total:.1f}s")
    return total


def write_result(ctx):
    """Write pipeline_result.json (paths + timings) into the capture folder."""
    lay, args = ctx.layout, ctx.args
    points = read_points(lay) if lay.points_json.exists() else {}
    gripper = read_gripper(lay) if lay.gripper_boxes.exists() else {}
    gm = gripper_mask_path(lay)
    result = {
        "capture_dir": str(lay.root),
        "video_path": str(lay.video),
        "depth_path": str(lay.depth),
        "apriltag_image": str(lay.apriltag_image),
        "first_frame": str(lay.first_frame),
        "points_overlay": str(lay.points_overlay),
        "object_a": {**points.get("object_a", {}), "mask_path": str(lay.mask_a)},
        "object_b": {**points.get("object_b", {}), "mask_path": str(lay.mask_b)},
        "gripper": {"box": (gripper.get("boxes") or [None])[0],
                    "score": (gripper.get("scores") or [None])[0],
                    "mask_path": str(gm) if gm else None},
        "tracking": {"path": str(lay.tracking), "calibrated_path": str(lay.calibrated),
                     "subsample_factor": args.subsample_factor},
        "gripper_trajectory": {"camera_frame": str(lay.gripper_traj),
                               "base_frame": str(lay.gripper_traj_base)},
        "T_robot_camera": str(lay.t_robot_camera),
        "contact": {"path": str(lay.contact)},
        "sam_audio": {"target": "" if args.skip_sam_audio else str(lay.sam_audio_target),
                      "residual": "" if args.skip_sam_audio else str(lay.sam_audio_residual),
                      "description": sam_audio_description(ctx),
                      "mask_choice": args.sam_audio_mask},
        "loudness": {"path": str(lay.loudness), "plot": str(lay.loudness_plot),
                     "source": loudness_source(ctx)},
        "pipeline_pkl": str(lay.pkl) if lay.pkl.exists() else "",
        "timings": {k: round(v, 1) for k, v in ctx.timings.items()},
    }
    lay.result_json.write_text(json.dumps(result, indent=2))
    log(f"result saved to {lay.result_json}")
