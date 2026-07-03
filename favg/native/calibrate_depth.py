#!/usr/bin/env python3
"""Calibrate TAPIP3D depth estimation using ground truth depth.

Finds scale and offset (depth_calibrated = scale * depth_estimated + offset)
by fitting on the first frame, then applies to all frames and 3D coordinates.

Usage:
    python calibrate_depth.py \
        --result tracking/result.npz \
        --depth-gt depth.npy \
        --output tracking/calibrated_result.npz \
        --vis-output overlays/depth_calibration.png \
        --fx 897.87 --fy 898.38 --cx 656.68 --cy 374.53
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import RANSACRegressor


def run(result, depth_gt, output, vis_output,
        fx=897.8701171875, fy=898.3770141601562,
        cx=656.6795654296875, cy=374.52691650390625,
        max_depth=1.0, vertical_tilt=False):

    # --- Load data ---
    data = dict(np.load(result))
    depth_gt_orig = np.load(depth_gt)  # (H_orig, W_orig)
    depths_est = data["depths"]  # (T, H_inf, W_inf)
    coords = data["coords"].copy()  # (T, N, 3)

    T, H_inf, W_inf = depths_est.shape
    H_orig, W_orig = depth_gt_orig.shape

    print(f"GT depth: {depth_gt_orig.shape}, estimated depth: {depths_est.shape}")
    print(f"scale ratio: H={H_inf/H_orig:.4f}, W={W_inf/W_orig:.4f}")

    # --- Resize GT depth to inference resolution ---
    # Use same method as TAPIP3D: bilinear with validity mask
    valid_mask = (depth_gt_orig > 0).astype(np.float32)
    depth_gt_resized = cv2.resize(depth_gt_orig, (W_inf, H_inf), interpolation=cv2.INTER_LINEAR)
    valid_resized = cv2.resize(valid_mask, (W_inf, H_inf), interpolation=cv2.INTER_LINEAR)
    depth_gt_resized = np.where(valid_resized > 0.5, depth_gt_resized / (valid_resized + 1e-6), 0.0)

    # --- Build real intrinsics at inference resolution ---
    scale_w = (W_inf - 1) / (W_orig - 1)
    scale_h = (H_inf - 1) / (H_orig - 1)
    K_real = np.array([
        [fx * scale_w, 0, cx * scale_w],
        [0, fy * scale_h, cy * scale_h],
        [0, 0, 1],
    ], dtype=np.float32)
    print(f"Real intrinsics (at inference res):\n{K_real}")

    # --- Find scale and offset on first frame ---
    d_est_0 = depths_est[0]  # (H_inf, W_inf)
    d_gt_0 = depth_gt_resized  # (H_inf, W_inf)

    # Only use pixels where both are valid AND within max_depth
    valid = (d_gt_0 > 0) & (d_est_0 > 0) & (d_gt_0 <= max_depth)
    print(f"Fitting within {max_depth}m: {valid.sum()} pixels ({valid.sum()/valid.size*100:.1f}%)")

    d_est_valid = d_est_0[valid].flatten()
    d_gt_valid = d_gt_0[valid].flatten()

    # Per-pixel v coordinates (row index) at inference resolution, used only
    # when --vertical-tilt is set. v grows downward: v=0 is top of image.
    vs_grid = np.broadcast_to(np.arange(H_inf, dtype=np.float32)[:, None],
                              (H_inf, W_inf))

    # RANSAC-robust linear fit
    ransac = RANSACRegressor(
        residual_threshold=0.02,  # 2cm inlier threshold
        min_samples=0.5,
        max_trials=1000,
        random_state=42,
    )
    if vertical_tilt:
        # Model: d_gt = a * d_est + b0 + b1 * v
        v_valid = vs_grid[valid].flatten()
        X = np.stack([d_est_valid, v_valid], axis=1)  # (N, 2)
        ransac.fit(X, d_gt_valid)
        a = float(ransac.estimator_.coef_[0])
        b1 = float(ransac.estimator_.coef_[1])
        b0 = float(ransac.estimator_.intercept_)
        scale = a       # kept for downstream compatibility (scalar part)
        offset = b0     # the v-independent piece
        inlier_ratio = ransac.inlier_mask_.mean()
        print(f"Calibration (RANSAC, vertical-tilt): "
              f"a={a:.6f}, b0={b0:.6f}, b1={b1:.6f} m/pixel, inlier={inlier_ratio:.1%}")
    else:
        # Model: d_gt = scale * d_est + offset (original behavior)
        ransac.fit(d_est_valid.reshape(-1, 1), d_gt_valid)
        scale = float(ransac.estimator_.coef_[0])
        offset = float(ransac.estimator_.intercept_)
        b1 = 0.0
        inlier_ratio = ransac.inlier_mask_.mean()
        print(f"Calibration (RANSAC): scale={scale:.6f}, offset={offset:.6f}, inlier={inlier_ratio:.1%}")

    # --- Apply calibration to all depths ---
    if vertical_tilt:
        # depth_cal[t, v, u] = a * depth_est[t, v, u] + b0 + b1 * v
        depths_cal = scale * depths_est + offset + b1 * vs_grid[None, :, :]
    else:
        depths_cal = scale * depths_est + offset
    print(f"Calibrated depth range: [{depths_cal.min():.4f}, {depths_cal.max():.4f}]")

    # --- Apply calibration to 3D coordinates ---
    # coords are derived from: coord = ray_direction * depth
    # where ray_direction = inv_K @ [u, v, 1] (constant per point).
    # So coord_z = depth, coord_x = (u-cx)/fx * depth, etc.
    #
    # Non-tilt:
    #   depth_new = scale * d + offset
    #   coord_new = coord_old * (scale + offset / coord_z_old)
    #
    # Vertical-tilt: we need each point's v (pixel row). Recover it from
    # the original coord via the camera model: v = cy + fy * y / z.
    #   depth_new = a * z + b0 + b1 * v
    #   coord_new = coord_old * depth_new / z
    depth_per_point = coords[:, :, 2:3]  # (T, N, 1)
    safe_depth = np.where(np.abs(depth_per_point) > 1e-6, depth_per_point, 1e-6)
    if vertical_tilt:
        cy_inf = float(K_real[1, 2])
        fy_inf = float(K_real[1, 1])
        v_per_point = cy_inf + fy_inf * coords[:, :, 1:2] / safe_depth  # (T, N, 1)
        depth_new = scale * depth_per_point + offset + b1 * v_per_point
        coords_cal = coords * (depth_new / safe_depth)
    else:
        coords_cal = coords * (scale + offset / safe_depth)

    print(f"Coords before: z=[{coords[0,:,2].min():.4f}, {coords[0,:,2].max():.4f}]")
    print(f"Coords after:  z=[{coords_cal[0,:,2].min():.4f}, {coords_cal[0,:,2].max():.4f}]")

    # --- Compute difference map for visualization (only within max_depth) ---
    d_cal_0 = depths_cal[0]
    vis_mask = valid  # only pixels within max_depth that were used for fitting
    diff = np.where(vis_mask, d_cal_0 - d_gt_0, np.nan)  # in meters

    # --- Save calibrated result ---
    data["depths"] = depths_cal.astype(np.float32)
    data["coords"] = coords_cal.astype(np.float32)
    data["intrinsics"] = np.tile(K_real, (T, 1, 1))
    # calibration = [scale, offset, b1]; b1==0 means plain 2-parameter fit.
    data["calibration"] = np.array([scale, offset, b1], dtype=np.float32)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **data)
    print(f"Saved calibrated result -> {output_path}")

    # --- Visualization (only within max_depth) ---
    # Mask out-of-range pixels as NaN so they render white
    d_gt_vis = np.where(vis_mask, d_gt_0, np.nan)
    d_cal_vis = np.where(vis_mask, d_cal_0, np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor("white")

    vmin_d = 0
    vmax_d = max_depth

    # Top left: GT depth (within range only)
    cmap_depth = plt.cm.viridis.copy()
    cmap_depth.set_bad("white")
    im0 = axes[0, 0].imshow(d_gt_vis, cmap=cmap_depth, vmin=vmin_d, vmax=vmax_d)
    axes[0, 0].set_title(f"Ground Truth Depth (<{max_depth}m)")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, label="meters")

    # Top right: Calibrated estimated depth (within range only)
    im1 = axes[0, 1].imshow(d_cal_vis, cmap=cmap_depth, vmin=vmin_d, vmax=vmax_d)
    axes[0, 1].set_title(f"Calibrated Est. Depth (s={scale:.3f}, o={offset:.3f})")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, label="meters")

    # Bottom left: Difference (calibrated - GT)
    cmap_diff = plt.cm.RdBu_r.copy()
    cmap_diff.set_bad("white")
    abs_vals = np.abs(diff[~np.isnan(diff)])
    vmax = np.percentile(abs_vals, 95) if len(abs_vals) > 0 else 0.1
    im2 = axes[1, 0].imshow(diff, cmap=cmap_diff, vmin=-vmax, vmax=vmax)
    axes[1, 0].set_title("Difference: Calibrated - GT\nRed=farther, Blue=closer")
    cbar2 = plt.colorbar(im2, ax=axes[1, 0], fraction=0.046)
    cbar2.set_label("meters")

    # Bottom right: Absolute error histogram
    abs_err = abs_vals
    axes[1, 1].hist(abs_err * 100, bins=100, color="steelblue", edgecolor="none")
    axes[1, 1].axvline(np.median(abs_err) * 100, color="red", linestyle="--",
                        label=f"median={np.median(abs_err)*100:.1f}cm")
    axes[1, 1].axvline(np.mean(abs_err) * 100, color="orange", linestyle="--",
                        label=f"mean={np.mean(abs_err)*100:.1f}cm")
    axes[1, 1].set_xlabel("Absolute Error (cm)")
    axes[1, 1].set_ylabel("Pixel Count")
    axes[1, 1].set_title(f"Error Distribution (<{max_depth}m)")
    axes[1, 1].legend()

    if vertical_tilt:
        title = (f"Depth Calibration with vertical tilt (<{max_depth}m): "
                 f"a={scale:.4f}, b0={offset:.4f}m, b1={b1*1000:.3f}mm/pixel")
    else:
        title = (f"Depth Calibration (fit within {max_depth}m): "
                 f"scale={scale:.4f}, offset={offset:.4f}m")
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    vis_path = Path(vis_output)
    vis_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(vis_path, dpi=150, bbox_inches="tight")
    print(f"Saved visualization -> {vis_path}")

    # Print summary stats
    print(f"\n--- Calibration Summary ---")
    print(f"  method:       RANSAC (2cm inlier threshold)"
          f"{' + vertical tilt' if vertical_tilt else ''}")
    print(f"  scale (a):    {scale:.6f}")
    print(f"  offset (b0):  {offset:.6f} m")
    if vertical_tilt:
        print(f"  tilt   (b1):  {b1:.6f} m/pixel "
              f"(= {b1 * 1000:.3f} mm per pixel down)")
    print(f"  inlier ratio: {inlier_ratio:.1%}")
    print(f"  median error: {np.median(abs_err)*100:.2f} cm")
    print(f"  mean error:   {np.mean(abs_err)*100:.2f} cm")
    print(f"  90th pct:     {np.percentile(abs_err, 90)*100:.2f} cm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True, help="TAPIP3D result .npz")
    ap.add_argument("--depth-gt", required=True, help="ground truth depth .npy (original resolution)")
    ap.add_argument("--output", required=True, help="output calibrated .npz")
    ap.add_argument("--vis-output", required=True, help="output visualization .png")
    ap.add_argument("--fx", type=float, default=897.8701171875)
    ap.add_argument("--fy", type=float, default=898.3770141601562)
    ap.add_argument("--cx", type=float, default=656.6795654296875)
    ap.add_argument("--cy", type=float, default=374.52691650390625)
    ap.add_argument("--max-depth", type=float, default=1.0, help="only fit within this depth range (meters)")
    ap.add_argument("--vertical-tilt", action="store_true",
                    help="fit offset as a linear function of pixel row v: "
                         "d_gt = a*d_est + b0 + b1*v. Corrects the common monocular "
                         "depth tilt where top-of-image is biased farther than bottom.")
    args = ap.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()

"""
How to run:

    python /workspace/force-aware-video-generation/calibrate_depth.py \
        --result /path/to/tracking/result.npz \
        --depth-gt /path/to/depth.npy \
        --output /path/to/tracking/calibrated_result.npz \
        --vis-output /path/to/overlays/depth_calibration.png
"""
