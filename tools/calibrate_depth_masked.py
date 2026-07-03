#!/usr/bin/env python3
"""Experimental: depth calibration using only masked regions (object A, B, gripper).

Instead of fitting on all pixels, only use pixels within the three object masks.
This focuses the calibration on the regions that actually matter for tracking.

Usage:
    python calibrate_depth_masked.py capture_20260413_205802
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import RANSACRegressor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture_dir", help="capture folder")
    ap.add_argument("--max-depth", type=float, default=1.0)
    args = ap.parse_args()

    capture = Path(args.capture_dir).resolve()

    # --- Load data ---
    depth_gt_orig = np.load(str(capture / "depth.npy"))  # (H_orig, W_orig)
    result = dict(np.load(str(capture / "tracking" / "result.npz")))
    depths_est = result["depths"]  # (T, H_inf, W_inf)

    mask_a = np.load(str(capture / "masks" / "object_a.npz"))["mask"]  # (N_vid, 1, H_orig, W_orig)
    mask_b = np.load(str(capture / "masks" / "object_b.npz"))["mask"]
    mask_g = np.load(str(capture / "masks" / "gripper.npz"))["mask"]

    T, H_inf, W_inf = depths_est.shape
    H_orig, W_orig = depth_gt_orig.shape

    print(f"GT: {H_orig}x{W_orig}, Est: {T} frames x {H_inf}x{W_inf}")
    print(f"Masks: A={mask_a.shape}, B={mask_b.shape}, G={mask_g.shape}")

    # --- Resize GT depth to inference resolution ---
    valid_mask = (depth_gt_orig > 0).astype(np.float32)
    depth_gt_resized = cv2.resize(depth_gt_orig, (W_inf, H_inf), interpolation=cv2.INTER_LINEAR)
    valid_resized = cv2.resize(valid_mask, (W_inf, H_inf), interpolation=cv2.INTER_LINEAR)
    depth_gt_resized = np.where(valid_resized > 0.5, depth_gt_resized / (valid_resized + 1e-6), 0.0)

    # --- Combine masks for frame 0, resize to inference resolution ---
    # Use frame 0 masks (same frame as GT depth)
    combined_orig = (mask_a[0, 0] | mask_b[0, 0] | mask_g[0, 0]).astype(np.uint8)
    combined_inf = cv2.resize(combined_orig, (W_inf, H_inf), interpolation=cv2.INTER_NEAREST).astype(bool)

    # Also get individual masks at inference res for per-region analysis
    masks_inf = {}
    for name, m in [("object_a", mask_a), ("object_b", mask_b), ("gripper", mask_g)]:
        masks_inf[name] = cv2.resize(m[0, 0].astype(np.uint8), (W_inf, H_inf),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)

    # --- Fitting pixels ---
    d_est_0 = depths_est[0]
    d_gt_0 = depth_gt_resized

    base_valid = (d_gt_0 > 0) & (d_est_0 > 0) & (d_gt_0 <= args.max_depth)
    masked_valid = base_valid & combined_inf
    all_valid = base_valid  # for comparison

    print(f"\nPixels for fitting:")
    print(f"  All valid (<{args.max_depth}m): {all_valid.sum():,}")
    print(f"  Masked only:                   {masked_valid.sum():,}")
    for name, m in masks_inf.items():
        n = (base_valid & m).sum()
        print(f"    {name}: {n:,}")

    # --- Fit: global (all pixels) ---
    d_est_all = d_est_0[all_valid].flatten()
    d_gt_all = d_gt_0[all_valid].flatten()
    ransac_all = RANSACRegressor(residual_threshold=0.02, min_samples=0.5, max_trials=1000, random_state=42)
    ransac_all.fit(d_est_all.reshape(-1, 1), d_gt_all)
    s_all = float(ransac_all.estimator_.coef_[0])
    o_all = float(ransac_all.estimator_.intercept_)
    inlier_all = ransac_all.inlier_mask_.mean()

    # --- Fit: masked only ---
    d_est_m = d_est_0[masked_valid].flatten()
    d_gt_m = d_gt_0[masked_valid].flatten()
    ransac_m = RANSACRegressor(residual_threshold=0.02, min_samples=0.5, max_trials=1000, random_state=42)
    ransac_m.fit(d_est_m.reshape(-1, 1), d_gt_m)
    s_mask = float(ransac_m.estimator_.coef_[0])
    o_mask = float(ransac_m.estimator_.intercept_)
    inlier_mask = ransac_m.inlier_mask_.mean()

    # --- Fit: per-region ---
    per_region = {}
    for name, m in masks_inf.items():
        region_valid = base_valid & m
        if region_valid.sum() < 100:
            print(f"  {name}: too few pixels, skipping")
            continue
        d_e = d_est_0[region_valid].flatten()
        d_g = d_gt_0[region_valid].flatten()
        r = RANSACRegressor(residual_threshold=0.02, min_samples=0.5, max_trials=1000, random_state=42)
        r.fit(d_e.reshape(-1, 1), d_g)
        per_region[name] = {
            "scale": float(r.estimator_.coef_[0]),
            "offset": float(r.estimator_.intercept_),
            "inlier": r.inlier_mask_.mean(),
        }

    # --- Print comparison ---
    print(f"\n{'Method':<25} {'Scale':>8} {'Offset':>10} {'Inlier':>8}")
    print("-" * 55)
    print(f"{'Global (all pixels)':<25} {s_all:>8.4f} {o_all:>10.4f} {inlier_all:>7.1%}")
    print(f"{'Masked (A+B+gripper)':<25} {s_mask:>8.4f} {o_mask:>10.4f} {inlier_mask:>7.1%}")
    for name, r in per_region.items():
        print(f"{'  ' + name:<25} {r['scale']:>8.4f} {r['offset']:>10.4f} {r['inlier']:>7.1%}")

    # --- Compute errors for each method ---
    methods = {
        "Global (all px)": (s_all, o_all),
        "Masked (A+B+G)": (s_mask, o_mask),
    }
    for name, r in per_region.items():
        methods[f"Per-region: {name}"] = (r["scale"], r["offset"])

    # Evaluate on masked region only (what we care about)
    print(f"\n--- Error on masked region only ---")
    print(f"{'Method':<25} {'Median':>8} {'Mean':>8} {'90th':>8}")
    print("-" * 55)
    for label, (s, o) in methods.items():
        d_cal = s * d_est_0 + o
        err = np.abs(d_cal - d_gt_0)[masked_valid]
        print(f"{label:<25} {np.median(err)*100:>7.2f}cm {np.mean(err)*100:>7.2f}cm {np.percentile(err, 90)*100:>7.2f}cm")

    # --- Also evaluate per-region fits only on their own region ---
    print(f"\n--- Per-region fit evaluated on own region ---")
    for name, r in per_region.items():
        region_valid = base_valid & masks_inf[name]
        d_cal = r["scale"] * d_est_0 + r["offset"]
        err = np.abs(d_cal - d_gt_0)[region_valid]
        print(f"  {name}: median={np.median(err)*100:.2f}cm, mean={np.mean(err)*100:.2f}cm, 90th={np.percentile(err, 90)*100:.2f}cm")

    # --- Visualization ---
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    cmap_diff = plt.cm.RdBu_r.copy()
    cmap_diff.set_bad("white")
    cmap_depth = plt.cm.viridis.copy()
    cmap_depth.set_bad("white")

    # Row 0: depth maps
    d_gt_vis = np.where(masked_valid, d_gt_0, np.nan)
    axes[0, 0].imshow(d_gt_vis, cmap=cmap_depth, vmin=0, vmax=args.max_depth)
    axes[0, 0].set_title("GT Depth (masked region)")

    d_cal_global = s_all * d_est_0 + o_all
    d_cal_masked = s_mask * d_est_0 + o_mask

    diff_global = np.where(masked_valid, d_cal_global - d_gt_0, np.nan)
    diff_masked = np.where(masked_valid, d_cal_masked - d_gt_0, np.nan)

    vmax = 0.08
    axes[0, 1].imshow(diff_global, cmap=cmap_diff, vmin=-vmax, vmax=vmax)
    axes[0, 1].set_title(f"Global fit error (s={s_all:.3f}, o={o_all:.3f})")
    axes[0, 2].imshow(diff_masked, cmap=cmap_diff, vmin=-vmax, vmax=vmax)
    axes[0, 2].set_title(f"Masked fit error (s={s_mask:.3f}, o={o_mask:.3f})")

    # Row 1: per-region diff + scatter + histogram
    # Per-region blended diff map
    diff_perregion = np.full_like(d_est_0, np.nan)
    for name, r in per_region.items():
        region_valid = base_valid & masks_inf[name]
        d_cal = r["scale"] * d_est_0 + r["offset"]
        diff_perregion[region_valid] = d_cal[region_valid] - d_gt_0[region_valid]
    axes[1, 0].imshow(diff_perregion, cmap=cmap_diff, vmin=-vmax, vmax=vmax)
    axes[1, 0].set_title("Per-region fit error")

    # Scatter: est vs GT (masked region)
    subsample = max(1, len(d_est_m) // 5000)
    axes[1, 1].scatter(d_est_m[::subsample], d_gt_m[::subsample], s=1, alpha=0.3, color="steelblue")
    xx = np.linspace(d_est_m.min(), d_est_m.max(), 100)
    axes[1, 1].plot(xx, s_all * xx + o_all, "r-", label=f"global: {s_all:.3f}x+{o_all:.3f}")
    axes[1, 1].plot(xx, s_mask * xx + o_mask, "g-", label=f"masked: {s_mask:.3f}x+{o_mask:.3f}")
    axes[1, 1].set_xlabel("Estimated depth")
    axes[1, 1].set_ylabel("GT depth")
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].set_title("Est vs GT (masked region)")
    axes[1, 1].set_aspect("equal")

    # Histogram comparison
    for label, (s, o), color in [
        ("Global", (s_all, o_all), "red"),
        ("Masked", (s_mask, o_mask), "green"),
    ]:
        err = np.abs((s * d_est_0 + o) - d_gt_0)[masked_valid] * 100
        axes[1, 2].hist(err, bins=80, alpha=0.5, color=color, label=f"{label} (med={np.median(err):.1f}cm)")
    if per_region:
        err_pr = np.abs(diff_perregion[masked_valid]) * 100
        axes[1, 2].hist(err_pr, bins=80, alpha=0.5, color="blue", label=f"Per-region (med={np.nanmedian(err_pr):.1f}cm)")
    axes[1, 2].set_xlabel("Absolute Error (cm)")
    axes[1, 2].set_ylabel("Count")
    axes[1, 2].set_title("Error Distribution (masked region)")
    axes[1, 2].legend(fontsize=9)

    plt.suptitle("Depth Calibration: Global vs Masked vs Per-Region", fontsize=14)
    plt.tight_layout()

    out_path = capture / "overlays" / "depth_calibration_masked.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
