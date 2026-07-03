"""TAPIP3D 3D point-tracking worker (runs in the `tapip3d` env).

Hosted by favg.host:
    track(video_path, mask_paths, output_path, subsample_factor=1, grid_spacing=8,
          fx=..., fy=..., cx=..., cy=...)
        -> {"output_path": ..., "num_queries": N, "num_frames": T}

load() loads the TAPIP3D checkpoint once, so batch runs over many captures
pay the model load a single time. MegaSAM depth estimation runs per request.

The TAPIP3D repo location comes from $TAPIP3D_DIR; checkpoint override via
the `checkpoint` request param. Camera intrinsics default to the capture rig.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TAPIP3D_DIR = Path(os.environ.get("TAPIP3D_DIR", "/workspace/TAPIP3D")).expanduser()
MEGASAM_INFERENCE = Path(
    os.environ.get(
        "MEGASAM_INFERENCE",
        str(TAPIP3D_DIR / "third_party" / "megasam" / "inference.py"),
    )
).expanduser()
sys.path.insert(0, str(TAPIP3D_DIR))

import cv2
import numpy as np
import torch
from utils.inference_utils import (load_model, read_video, inference,
                                   resize_depth_bilinear)
from utils.common_utils import setup_logger
from annotation.megasam import MegaSAMAnnotator
from datasets.data_ops import _filter_one_depth

DEFAULT_CHECKPOINT = str(TAPIP3D_DIR / "checkpoints" / "tapip3d_final.pth")
DEVICE = "cuda"

# Capture-rig intrinsics (RealSense at original video resolution)
DEFAULT_FX = 897.8701171875
DEFAULT_FY = 898.3770141601562
DEFAULT_CX = 656.6795654296875
DEFAULT_CY = 374.52691650390625


def load():
    setup_logger()
    print(f"loading TAPIP3D model: {DEFAULT_CHECKPOINT}", flush=True)
    model = load_model(DEFAULT_CHECKPOINT)
    model.to(DEVICE)
    return model


def get_mask_queries(mask, depths, intrinsics, extrinsics, grid_spacing=8):
    """Generate query points within a mask region.

    mask (H, W) bool; depths (T, H, W); intrinsics (T, 3, 3); extrinsics (T, 4, 4).
    Returns queries (N, 4) [frame_idx=0, world_x, world_y, world_z].
    """
    device = depths.device
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return torch.zeros((0, 4), device=device)

    # Grid-aligned subsampling within the mask
    grid_mask = (xs % grid_spacing == 0) & (ys % grid_spacing == 0)
    xs, ys = xs[grid_mask], ys[grid_mask]
    if len(xs) == 0:
        return torch.zeros((0, 4), device=device)

    xy = torch.tensor(np.stack([xs, ys], axis=-1), dtype=torch.float32, device=device)
    d = depths[0, ys, xs]
    valid = d > 0
    xy, d = xy[valid], d[valid]
    if len(xy) == 0:
        return torch.zeros((0, 4), device=device)

    # 2D + depth -> 3D world coordinates
    inv_intrinsics0 = torch.linalg.inv(intrinsics[0])
    inv_extrinsics0 = torch.linalg.inv(extrinsics[0])
    xy_homo = torch.cat([xy, torch.ones(len(xy), 1, device=device)], dim=-1)
    cam_coords = (inv_intrinsics0 @ xy_homo.T).T
    local_coords = cam_coords * d[:, None]
    local_homo = torch.cat(
        [local_coords, torch.ones(len(local_coords), 1, device=device)], dim=-1)
    world_coords = (inv_extrinsics0 @ local_homo.T).T[:, :3]

    return torch.cat(
        [torch.zeros(len(world_coords), 1, device=device), world_coords], dim=-1)


def track(model, video_path, mask_paths, output_path, subsample_factor=1,
          grid_spacing=8, fx=DEFAULT_FX, fy=DEFAULT_FY, cx=DEFAULT_CX,
          cy=DEFAULT_CY, resolution_factor=2, num_iters=6,
          support_grid_size=16, depth_model="moge", num_threads=8):
    print(f"reading video: {video_path}", flush=True)
    video = read_video(str(video_path))
    T_orig, H_orig, W_orig, _ = video.shape

    if subsample_factor > 1:
        video = video[::subsample_factor]
    T = len(video)
    print(f"video: {T_orig} frames -> {T} (subsample={subsample_factor}), "
          f"{H_orig}x{W_orig}", flush=True)

    # Union of first-frame masks
    union_mask = np.zeros((H_orig, W_orig), dtype=bool)
    for mp in mask_paths:
        m = np.load(mp)["mask"]  # (N_frames, 1, H, W)
        union_mask |= m[0, 0]
    print(f"union mask: {union_mask.sum()} pixels", flush=True)

    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    intrinsics = np.tile(K, (T, 1, 1))

    # Inference resolution preserving aspect ratio
    base_h, base_w = model.image_size  # (384, 512)
    scale = np.sqrt(resolution_factor)
    aspect = W_orig / H_orig
    inf_h = int(base_h * scale)
    inf_w = int(round(inf_h * aspect))
    inf_h -= inf_h % 2
    inf_w -= inf_w % 2
    inference_res = (inf_h, inf_w)
    model.set_image_size(inference_res)
    print(f"inference resolution: {inference_res}", flush=True)

    # Depth estimation with MegaSAM
    print(f"running depth estimation ({depth_model}) ...", flush=True)
    megasam = MegaSAMAnnotator(
        script_path=MEGASAM_INFERENCE,
        depth_model=depth_model,
        resolution=inference_res[0] * inference_res[1],
    )
    megasam.to(DEVICE)
    depths, intrinsics_est, extrinsics = megasam.process_video(
        video, gt_intrinsics=intrinsics, return_raw_depths=True
    )
    if intrinsics_est is not None:
        intrinsics = intrinsics_est
    _original_res = video.shape[1:3]
    extrinsics_np = extrinsics if extrinsics is not None else np.tile(np.eye(4), (T, 1, 1))

    # Scale intrinsics for inference resolution
    intrinsics[:, 0, :] *= (inference_res[1] - 1) / (_original_res[1] - 1)
    intrinsics[:, 1, :] *= (inference_res[0] - 1) / (_original_res[0] - 1)

    # Resize video and depths, filter depths
    with ThreadPoolExecutor(num_threads) as executor:
        video_futures = [executor.submit(cv2.resize, rgb, (inference_res[1], inference_res[0]),
                                         interpolation=cv2.INTER_LINEAR) for rgb in video]
        depths_futures = [executor.submit(resize_depth_bilinear, d, (inference_res[1], inference_res[0]))
                          for d in depths]
        video_resized = np.stack([f.result() for f in video_futures])
        depths_resized = np.stack([f.result() for f in depths_futures])

        depths_futures = [executor.submit(_filter_one_depth, d, 0.08, 15, K_i)
                          for d, K_i in zip(depths_resized, intrinsics)]
        depths_resized = np.stack([f.result() for f in depths_futures])

    mask_resized = cv2.resize(union_mask.astype(np.uint8),
                              (inference_res[1], inference_res[0]),
                              interpolation=cv2.INTER_NEAREST).astype(bool)

    video_t = (torch.from_numpy(video_resized).permute(0, 3, 1, 2).float() / 255.0).to(DEVICE)
    depths_t = torch.from_numpy(depths_resized).float().to(DEVICE)
    intrinsics_t = torch.from_numpy(intrinsics).float().to(DEVICE)
    extrinsics_t = torch.from_numpy(extrinsics_np).float().to(DEVICE)

    query_point = get_mask_queries(mask_resized, depths_t, intrinsics_t,
                                   extrinsics_t, grid_spacing=grid_spacing)
    print(f"query points: {query_point.shape[0]}", flush=True)
    if query_point.shape[0] == 0:
        raise RuntimeError("no valid query points found in mask")

    print("running TAPIP3D inference ...", flush=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        coords, visibs = inference(
            model=model,
            video=video_t,
            depths=depths_t,
            intrinsics=intrinsics_t,
            extrinsics=extrinsics_t,
            query_point=query_point,
            num_iters=num_iters,
            grid_size=support_grid_size,
        )

    output_path = Path(output_path)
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
        subsample_factor=subsample_factor,
        original_resolution=np.array([H_orig, W_orig]),
    )
    print(f"results saved to {output_path}", flush=True)

    return {
        "output_path": str(output_path),
        "num_queries": int(query_point.shape[0]),
        "num_frames": int(T),
    }


HANDLERS = {"track": track}
