#!/usr/bin/env python3
"""Run TAPIP3D point tracking on a video with mask-based query points.

Takes a video, union of masks, and known intrinsics, then runs 3D point
tracking only within the masked regions.
"""

import argparse
import json
import sys
import os
from pathlib import Path

TAPIP3D_DIR = Path(os.environ.get("TAPIP3D_DIR", "/workspace/TAPIP3D")).expanduser()
MEGASAM_INFERENCE = Path(
    os.environ.get(
        "MEGASAM_INFERENCE",
        str(TAPIP3D_DIR / "third_party" / "megasam" / "inference.py"),
    )
).expanduser()
sys.path.insert(0, str(TAPIP3D_DIR))

import numpy as np
import torch
from utils.inference_utils import load_model, read_video, inference, get_grid_queries, resize_depth_bilinear
from utils.common_utils import setup_logger
from annotation.megasam import MegaSAMAnnotator
from concurrent.futures import ThreadPoolExecutor
from datasets.data_ops import _filter_one_depth
from einops import repeat
import cv2
import logging

logger = logging.getLogger(__name__)


def default_tapip3d_checkpoint():
    return str(TAPIP3D_DIR / "checkpoints" / "tapip3d_final.pth")


def get_mask_queries(mask, depths, intrinsics, extrinsics, grid_spacing=8):
    """Generate query points within a mask region.

    Args:
        mask: (H, W) bool, True = region of interest
        depths: (T, H, W) tensor
        intrinsics: (T, 3, 3) tensor
        extrinsics: (T, 4, 4) tensor
        grid_spacing: sample every Nth pixel within mask

    Returns:
        queries: (N, 4) tensor [frame_idx=0, world_x, world_y, world_z]
    """
    device = depths.device
    H, W = mask.shape

    # Get all pixel coordinates within mask
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return torch.zeros((0, 4), device=device)

    # Subsample points on a grid within mask
    # Create a grid-aligned sampling: only keep points where both x and y are on grid
    grid_mask = (xs % grid_spacing == 0) & (ys % grid_spacing == 0)
    xs = xs[grid_mask]
    ys = ys[grid_mask]

    if len(xs) == 0:
        return torch.zeros((0, 4), device=device)

    xy = torch.tensor(np.stack([xs, ys], axis=-1), dtype=torch.float32, device=device)  # (N, 2)

    # Look up depth at each point
    d = depths[0, ys, xs]  # (N,)
    valid = d > 0
    xy = xy[valid]
    d = d[valid]

    if len(xy) == 0:
        return torch.zeros((0, 4), device=device)

    # Convert 2D + depth to 3D world coordinates
    inv_intrinsics0 = torch.linalg.inv(intrinsics[0])
    inv_extrinsics0 = torch.linalg.inv(extrinsics[0])

    xy_homo = torch.cat([xy, torch.ones(len(xy), 1, device=device)], dim=-1)  # (N, 3)
    cam_coords = (inv_intrinsics0 @ xy_homo.T).T  # (N, 3)
    local_coords = cam_coords * d[:, None]  # (N, 3)
    local_homo = torch.cat([local_coords, torch.ones(len(local_coords), 1, device=device)], dim=-1)  # (N, 4)
    world_coords = (inv_extrinsics0 @ local_homo.T).T[:, :3]  # (N, 3)

    queries = torch.cat([torch.zeros(len(world_coords), 1, device=device), world_coords], dim=-1)  # (N, 4)
    logger.info(f"mask query points: {len(queries)} (grid_spacing={grid_spacing})")
    return queries


def main():
    setup_logger()

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path to video.mp4")
    ap.add_argument("--mask-paths", nargs="+", required=True, help="mask .npz files to union")
    ap.add_argument("--output", required=True, help="output .npz path")
    ap.add_argument("--subsample-factor", type=int, default=1, help="keep every Nth frame")
    ap.add_argument("--grid-spacing", type=int, default=8, help="sample every Nth pixel within mask")
    ap.add_argument("--fx", type=float, default=897.8701171875)
    ap.add_argument("--fy", type=float, default=898.3770141601562)
    ap.add_argument("--cx", type=float, default=656.6795654296875)
    ap.add_argument("--cy", type=float, default=374.52691650390625)
    ap.add_argument("--checkpoint", default=default_tapip3d_checkpoint())
    ap.add_argument("--resolution-factor", type=int, default=2)
    ap.add_argument("--num-iters", type=int, default=6)
    ap.add_argument("--support-grid-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--depth-model", default="moge")
    ap.add_argument("--num-threads", type=int, default=8)
    args = ap.parse_args()

    # --- Load video ---
    logger.info(f"reading video: {args.video}")
    video = read_video(args.video)
    T_orig, H_orig, W_orig, _ = video.shape
    logger.info(f"video: {T_orig} frames, {H_orig}x{W_orig}")

    # --- Subsample frames ---
    if args.subsample_factor > 1:
        video = video[::args.subsample_factor]
        logger.info(f"subsampled: {len(video)} frames (factor={args.subsample_factor})")

    T = len(video)

    # --- Load and union masks (first frame only) ---
    union_mask = np.zeros((H_orig, W_orig), dtype=bool)
    for mp in args.mask_paths:
        m = np.load(mp)["mask"]  # (N_frames, 1, H, W)
        union_mask |= m[0, 0]  # first frame, squeeze channel dim
        logger.info(f"loaded mask {mp}: {m.shape}, first frame pixels={m[0,0].sum()}")
    logger.info(f"union mask: {union_mask.sum()} pixels ({union_mask.sum()/union_mask.size*100:.1f}%)")

    # --- Build intrinsics (original video resolution) ---
    K = np.array([
        [args.fx, 0, args.cx],
        [0, args.fy, args.cy],
        [0, 0, 1],
    ], dtype=np.float64)
    intrinsics = np.tile(K, (T, 1, 1))  # (T, 3, 3)

    # --- Load model ---
    logger.info(f"loading model: {args.checkpoint}")
    model = load_model(args.checkpoint)
    model.to(args.device)

    # Compute inference resolution preserving aspect ratio
    base_h, base_w = model.image_size  # (384, 512)
    scale = np.sqrt(args.resolution_factor)
    # Scale based on video aspect ratio
    aspect = W_orig / H_orig
    inf_h = int(base_h * scale)
    inf_w = int(round(inf_h * aspect))
    # Make both even (some models need this)
    inf_h = inf_h - (inf_h % 2)
    inf_w = inf_w - (inf_w % 2)
    inference_res = (inf_h, inf_w)
    logger.info(f"inference resolution: {inference_res} (video aspect={aspect:.3f})")
    model.set_image_size(inference_res)

    # --- Depth estimation with MegaSAM ---
    logger.info(f"running depth estimation ({args.depth_model}) ...")
    megasam = MegaSAMAnnotator(
        script_path=MEGASAM_INFERENCE,
        depth_model=args.depth_model,
        resolution=inference_res[0] * inference_res[1],
    )
    megasam.to(args.device)
    depths, intrinsics_est, extrinsics = megasam.process_video(
        video, gt_intrinsics=intrinsics, return_raw_depths=True
    )
    # Use estimated intrinsics if MegaSAM overrides, otherwise keep ours
    if intrinsics_est is not None:
        intrinsics = intrinsics_est
    _original_res = video.shape[1:3]

    extrinsics_np = extrinsics
    if extrinsics is None:
        extrinsics_np = np.tile(np.eye(4), (T, 1, 1))

    # --- Scale intrinsics for inference resolution ---
    intrinsics[:, 0, :] *= (inference_res[1] - 1) / (_original_res[1] - 1)
    intrinsics[:, 1, :] *= (inference_res[0] - 1) / (_original_res[0] - 1)

    # --- Resize video and depths ---
    with ThreadPoolExecutor(args.num_threads) as executor:
        video_futures = [executor.submit(cv2.resize, rgb, (inference_res[1], inference_res[0]),
                                         interpolation=cv2.INTER_LINEAR) for rgb in video]
        depths_futures = [executor.submit(resize_depth_bilinear, d, (inference_res[1], inference_res[0]))
                          for d in depths]
        video_resized = np.stack([f.result() for f in video_futures])
        depths_resized = np.stack([f.result() for f in depths_futures])

        depths_futures = [executor.submit(_filter_one_depth, d, 0.08, 15, K_i)
                          for d, K_i in zip(depths_resized, intrinsics)]
        depths_resized = np.stack([f.result() for f in depths_futures])

    # --- Resize union mask to inference resolution ---
    mask_resized = cv2.resize(union_mask.astype(np.uint8), (inference_res[1], inference_res[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)

    # --- Convert to tensors ---
    video_t = (torch.from_numpy(video_resized).permute(0, 3, 1, 2).float() / 255.0).to(args.device)
    depths_t = torch.from_numpy(depths_resized).float().to(args.device)
    intrinsics_t = torch.from_numpy(intrinsics).float().to(args.device)
    extrinsics_t = torch.from_numpy(extrinsics_np).float().to(args.device)

    # --- Generate query points within mask ---
    query_point = get_mask_queries(
        mask_resized, depths_t, intrinsics_t, extrinsics_t,
        grid_spacing=args.grid_spacing,
    )
    logger.info(f"query points: {query_point.shape[0]}")

    if query_point.shape[0] == 0:
        logger.error("no valid query points found in mask!")
        sys.exit(1)

    support_grid_size = args.support_grid_size

    # --- Run inference ---
    logger.info("running TAPIP3D inference ...")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        coords, visibs = inference(
            model=model,
            video=video_t,
            depths=depths_t,
            intrinsics=intrinsics_t,
            extrinsics=extrinsics_t,
            query_point=query_point,
            num_iters=args.num_iters,
            grid_size=support_grid_size,
        )

    # --- Save results ---
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        video=video_t.cpu().numpy(),
        depths=depths_t.cpu().numpy(),
        intrinsics=intrinsics_t.cpu().numpy(),
        extrinsics=extrinsics_t.cpu().numpy(),
        coords=coords.cpu().numpy(),
        visibs=visibs.cpu().numpy(),
        query_points=query_point.cpu().numpy(),
        subsample_factor=args.subsample_factor,
        original_resolution=np.array([H_orig, W_orig]),
    )
    logger.info(f"results saved to {output_path}")
    logger.info(f"coords: {coords.shape}, visibs: {visibs.shape}")


if __name__ == "__main__":
    main()

"""
How to run:

    conda activate tapip3d
    python /workspace/force-aware-video-generation/run_tapip3d.py \
        --video /path/to/video.mp4 \
        --mask-paths mask_a.npz mask_b.npz mask_gripper.npz \
        --output /path/to/tracking_result.npz \
        --subsample-factor 6 \
        --grid-spacing 8
"""
