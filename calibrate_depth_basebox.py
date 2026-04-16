#!/usr/bin/env python3
"""Experimental: depth calibration by filtering in robot base frame.

1. Back-project all pixels to 3D (camera frame) using estimated depth
2. Transform to base frame using T_robot_camera
3. Keep only points within a bounding box in base frame
4. Fit scale/offset on those points only
5. Visualize the base-frame point cloud and the bounding box

Usage:
    python calibrate_depth_basebox.py capture_20260413_205802
    python calibrate_depth_basebox.py capture_20260413_205802 --x-range 0.3 1.0 --y-range 0 1 --z-range 0.05 0.4
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import RANSACRegressor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir")
    ap.add_argument("--max-depth", type=float, default=2.0)
    ap.add_argument("--x-range", type=float, nargs=2, default=[0.3, 1.0])
    ap.add_argument("--y-range", type=float, nargs=2, default=[0.0, 1.0])
    ap.add_argument("--z-range", type=float, nargs=2, default=[0.05, 0.4])
    ap.add_argument("--output", default="", help="if set, save calibrated result .npz (same format as calibrate_depth.py)")
    args = ap.parse_args()

    capture = Path(args.capture_dir).resolve()

    # --- Load ---
    depth_gt_orig = np.load(str(capture / "depth.npy"))  # (H, W)
    result = dict(np.load(str(capture / "tracking" / "result.npz")))
    depths_est = result["depths"]  # (T, H_inf, W_inf)

    with open(str(capture / "T_robot_camera.json")) as f:
        T_robot_camera = np.array(json.load(f)["T_robot_camera"])  # (4, 4)

    T_frames, H_inf, W_inf = depths_est.shape
    H_orig, W_orig = depth_gt_orig.shape

    # --- Intrinsics at original resolution ---
    fx, fy = 897.8701171875, 898.3770141601562
    cx, cy = 656.6795654296875, 374.52691650390625

    # --- Resize GT depth to original resolution is already there ---
    # Work at original resolution for better precision
    d_est_0_inf = depths_est[0]  # (H_inf, W_inf)
    d_est_0 = cv2.resize(d_est_0_inf, (W_orig, H_orig), interpolation=cv2.INTER_LINEAR)
    d_gt_0 = depth_gt_orig

    print(f"Original res: {W_orig}x{H_orig}")
    print(f"T_robot_camera:\n{T_robot_camera}")

    # --- Back-project estimated depth to 3D camera frame ---
    v, u = np.mgrid[0:H_orig, 0:W_orig]
    valid = (d_est_0 > 0) & (d_gt_0 > 0) & (d_gt_0 < args.max_depth)

    d_est_valid = d_est_0[valid]
    d_gt_valid = d_gt_0[valid]
    u_valid = u[valid].astype(np.float64)
    v_valid = v[valid].astype(np.float64)

    # Camera frame 3D using GT depth (this is our "ground truth" 3D)
    x_gt = (u_valid - cx) / fx * d_gt_valid
    y_gt = (v_valid - cy) / fy * d_gt_valid
    z_gt = d_gt_valid
    pts_cam_gt = np.stack([x_gt, y_gt, z_gt], axis=-1)  # (N, 3)

    # Transform GT points to base frame
    pts_cam_gt_h = np.hstack([pts_cam_gt, np.ones((len(pts_cam_gt), 1))])
    pts_base_gt = (T_robot_camera @ pts_cam_gt_h.T).T[:, :3]  # (N, 3)

    print(f"Total valid pixels: {valid.sum():,}")
    print(f"Base frame range:")
    print(f"  X: [{pts_base_gt[:, 0].min():.3f}, {pts_base_gt[:, 0].max():.3f}]")
    print(f"  Y: [{pts_base_gt[:, 1].min():.3f}, {pts_base_gt[:, 1].max():.3f}]")
    print(f"  Z: [{pts_base_gt[:, 2].min():.3f}, {pts_base_gt[:, 2].max():.3f}]")

    # --- Filter by bounding box in base frame ---
    xmin, xmax = args.x_range
    ymin, ymax = args.y_range
    zmin, zmax = args.z_range
    inbox = (
        (pts_base_gt[:, 0] >= xmin) & (pts_base_gt[:, 0] <= xmax) &
        (pts_base_gt[:, 1] >= ymin) & (pts_base_gt[:, 1] <= ymax) &
        (pts_base_gt[:, 2] >= zmin) & (pts_base_gt[:, 2] <= zmax)
    )

    print(f"\nBounding box: X=[{xmin}, {xmax}], Y=[{ymin}, {ymax}], Z=[{zmin}, {zmax}]")
    print(f"Points in box: {inbox.sum():,} / {len(inbox):,} ({inbox.mean():.1%})")

    d_est_inbox = d_est_valid[inbox]
    d_gt_inbox = d_gt_valid[inbox]

    # --- Fit: global (all valid pixels) ---
    ransac_all = RANSACRegressor(residual_threshold=0.02, min_samples=0.5, max_trials=1000, random_state=42)
    ransac_all.fit(d_est_valid.reshape(-1, 1), d_gt_valid)
    s_all = float(ransac_all.estimator_.coef_[0])
    o_all = float(ransac_all.estimator_.intercept_)
    inlier_all = ransac_all.inlier_mask_.mean()

    # --- Fit: base-frame box only ---
    ransac_box = RANSACRegressor(residual_threshold=0.02, min_samples=0.5, max_trials=1000, random_state=42)
    ransac_box.fit(d_est_inbox.reshape(-1, 1), d_gt_inbox)
    s_box = float(ransac_box.estimator_.coef_[0])
    o_box = float(ransac_box.estimator_.intercept_)
    inlier_box = ransac_box.inlier_mask_.mean()

    # --- Print ---
    print(f"\n{'Method':<30} {'Scale':>8} {'Offset':>10} {'Inlier':>8}")
    print("-" * 60)
    print(f"{'Global (all pixels)':<30} {s_all:>8.4f} {o_all:>10.4f} {inlier_all:>7.1%}")
    print(f"{'Base-frame box':<30} {s_box:>8.4f} {o_box:>10.4f} {inlier_box:>7.1%}")

    # --- Evaluate on box region ---
    print(f"\n--- Error evaluated on box region ---")
    print(f"{'Method':<30} {'Median':>8} {'Mean':>8} {'90th':>8}")
    print("-" * 60)
    for label, s, o in [("Global", s_all, o_all), ("Base-frame box", s_box, o_box)]:
        err = np.abs(s * d_est_inbox + o - d_gt_inbox)
        print(f"{label:<30} {np.median(err)*100:>7.2f}cm {np.mean(err)*100:>7.2f}cm {np.percentile(err, 90)*100:>7.2f}cm")

    # --- Also evaluate on ALL valid pixels ---
    print(f"\n--- Error evaluated on ALL valid pixels ---")
    print(f"{'Method':<30} {'Median':>8} {'Mean':>8} {'90th':>8}")
    print("-" * 60)
    for label, s, o in [("Global", s_all, o_all), ("Base-frame box", s_box, o_box)]:
        err = np.abs(s * d_est_valid + o - d_gt_valid)
        print(f"{label:<30} {np.median(err)*100:>7.2f}cm {np.mean(err)*100:>7.2f}cm {np.percentile(err, 90)*100:>7.2f}cm")

    # --- Save calibrated result (if requested) ---
    if args.output:
        coords = result["coords"].copy()  # (T, N, 3)

        # Apply basebox calibration to inference-resolution depths
        depths_cal = s_box * depths_est + o_box

        # Apply to 3D coordinates (same derivation as calibrate_depth.py)
        depth_per_point = coords[:, :, 2:3]
        safe_depth = np.where(np.abs(depth_per_point) > 1e-6, depth_per_point, 1e-6)
        coords_cal = coords * (s_box + o_box / safe_depth)

        # Build intrinsics at inference resolution
        scale_w = (W_inf - 1) / (W_orig - 1)
        scale_h = (H_inf - 1) / (H_orig - 1)
        K_real = np.array([
            [fx * scale_w, 0, cx * scale_w],
            [0, fy * scale_h, cy * scale_h],
            [0, 0, 1],
        ], dtype=np.float32)

        out_data = dict(result)
        out_data["depths"] = depths_cal.astype(np.float32)
        out_data["coords"] = coords_cal.astype(np.float32)
        out_data["intrinsics"] = np.tile(K_real, (T_frames, 1, 1))
        out_data["calibration"] = np.array([s_box, o_box], dtype=np.float32)

        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **out_data)
        print(f"\nSaved calibrated result (basebox) -> {out_path}")

    # --- Visualization ---
    fig = plt.figure(figsize=(20, 14))

    # 1) Top-down view of base-frame point cloud, colored by depth error (global)
    ax1 = fig.add_subplot(2, 3, 1)
    err_global = (s_all * d_est_valid + o_all) - d_gt_valid
    subsample = max(1, len(pts_base_gt) // 50000)
    sc = ax1.scatter(pts_base_gt[::subsample, 0], pts_base_gt[::subsample, 1],
                     c=err_global[::subsample] * 100, cmap="RdBu_r", s=0.5, vmin=-10, vmax=10)
    # Draw bounding box
    rect = plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                          fill=False, edgecolor="lime", linewidth=2, linestyle="--")
    ax1.add_patch(rect)
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)")
    ax1.set_title("Top view (XY): global error (cm)")
    ax1.set_aspect("equal")
    plt.colorbar(sc, ax=ax1, label="cm")

    # 2) Front view
    ax2 = fig.add_subplot(2, 3, 2)
    sc2 = ax2.scatter(pts_base_gt[::subsample, 0], pts_base_gt[::subsample, 2],
                      c=err_global[::subsample] * 100, cmap="RdBu_r", s=0.5, vmin=-10, vmax=10)
    rect2 = plt.Rectangle((xmin, zmin), xmax - xmin, zmax - zmin,
                           fill=False, edgecolor="lime", linewidth=2, linestyle="--")
    ax2.add_patch(rect2)
    ax2.set_xlabel("X (m)"); ax2.set_ylabel("Z (m)")
    ax2.set_title("Front view (XZ): global error (cm)")
    ax2.set_aspect("equal")
    plt.colorbar(sc2, ax=ax2, label="cm")

    # 3) Side view
    ax3 = fig.add_subplot(2, 3, 3)
    sc3 = ax3.scatter(pts_base_gt[::subsample, 1], pts_base_gt[::subsample, 2],
                      c=err_global[::subsample] * 100, cmap="RdBu_r", s=0.5, vmin=-10, vmax=10)
    rect3 = plt.Rectangle((ymin, zmin), ymax - ymin, zmax - zmin,
                           fill=False, edgecolor="lime", linewidth=2, linestyle="--")
    ax3.add_patch(rect3)
    ax3.set_xlabel("Y (m)"); ax3.set_ylabel("Z (m)")
    ax3.set_title("Side view (YZ): global error (cm)")
    ax3.set_aspect("equal")
    plt.colorbar(sc3, ax=ax3, label="cm")

    # 4) Scatter: est vs GT (box region)
    ax4 = fig.add_subplot(2, 3, 4)
    sub_box = max(1, len(d_est_inbox) // 5000)
    ax4.scatter(d_est_inbox[::sub_box], d_gt_inbox[::sub_box], s=1, alpha=0.3, color="steelblue")
    xx = np.linspace(d_est_inbox.min(), d_est_inbox.max(), 100)
    ax4.plot(xx, s_all * xx + o_all, "r-", lw=2, label=f"global: {s_all:.3f}x+{o_all:.3f}")
    ax4.plot(xx, s_box * xx + o_box, "g-", lw=2, label=f"box: {s_box:.3f}x+{o_box:.3f}")
    ax4.set_xlabel("Estimated depth"); ax4.set_ylabel("GT depth")
    ax4.set_title("Est vs GT (box region)")
    ax4.legend(fontsize=9)
    ax4.set_aspect("equal")

    # 5) Image with box-region pixels highlighted
    ax5 = fig.add_subplot(2, 3, 5)
    from PIL import Image
    img = np.array(Image.open(str(capture / "image.png")))
    ax5.imshow(img)
    # Create a mask of pixels that are in the box
    inbox_image = np.zeros((H_orig, W_orig), dtype=bool)
    # valid is (H, W) bool; inbox is (N_valid,) bool — map back
    valid_indices = np.where(valid.ravel())[0]
    inbox_indices = valid_indices[inbox]
    inbox_rows = inbox_indices // W_orig
    inbox_cols = inbox_indices % W_orig
    inbox_image[inbox_rows, inbox_cols] = True
    overlay = np.zeros((*img.shape[:2], 4), dtype=np.uint8)
    overlay[inbox_image] = [0, 255, 0, 80]
    ax5.imshow(overlay)
    ax5.set_title(f"Pixels in base-frame box ({inbox.sum():,} px)")

    # 6) Error histogram comparison
    ax6 = fig.add_subplot(2, 3, 6)
    for label, s, o, color in [("Global", s_all, o_all, "red"), ("Base-frame box", s_box, o_box, "green")]:
        err = np.abs(s * d_est_inbox + o - d_gt_inbox) * 100
        ax6.hist(err, bins=80, alpha=0.5, color=color, label=f"{label} (med={np.median(err):.1f}cm)")
    ax6.set_xlabel("Absolute Error (cm)")
    ax6.set_ylabel("Count")
    ax6.set_title("Error on box region")
    ax6.legend(fontsize=9)

    plt.suptitle(f"Depth Calibration: Base-Frame Bounding Box\n"
                 f"X=[{xmin},{xmax}], Y=[{ymin},{ymax}], Z=[{zmin},{zmax}]", fontsize=14)
    plt.tight_layout()

    out_path = capture / "overlays" / "depth_calibration_basebox.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
