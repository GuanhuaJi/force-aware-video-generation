#!/usr/bin/env python3
"""Extract gripper rigid-body trajectory from calibrated tracking + gripper mask.

For each frame, finds the rigid-body transformation (R, t) of the gripper
relative to frame 0, using 3D tracked points within the gripper mask.

Outputs:
  - trajectory .npz with per-frame R (Tx3x3) and t (Tx3)
  - visualization .png showing 3D trajectory with orientation axes at 5 keyframes
"""

import argparse
from pathlib import Path

import cv2
import imageio.v3 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np


def fit_rigid_transform(P, Q):
    """Find rigid transform (R, t) such that Q ≈ R @ P + t.

    Uses SVD-based least squares (Arun et al. 1987).
    P, Q: (N, 3) point sets.
    Returns R (3,3), t (3,).
    """
    centroid_P = P.mean(axis=0)
    centroid_Q = Q.mean(axis=0)
    P_c = P - centroid_P
    Q_c = Q - centroid_Q
    H = P_c.T @ Q_c  # (3, 3)
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, 1, d])  # correct for reflection
    R = Vt.T @ D @ U.T
    t = centroid_Q - R @ centroid_P
    return R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrated", required=True, help="calibrated_result.npz")
    ap.add_argument("--original", required=True, help="original (uncalibrated) result.npz for projection")
    ap.add_argument("--gripper-mask", required=True, help="gripper mask .npz")
    ap.add_argument("--video", required=True, help="original video.mp4 for overlay")
    ap.add_argument("--output", required=True, help="output trajectory .npz")
    ap.add_argument("--vis-output", required=True, help="output visualization .png")
    ap.add_argument("--overlay-output", required=True, help="output overlay .mp4")
    ap.add_argument("--subsample-factor", type=int, default=6, help="frames subsample factor used in tracking")
    args = ap.parse_args()

    # --- Load data ---
    data_cal = np.load(args.calibrated)
    data_orig = np.load(args.original)
    coords = data_cal["coords"]  # (T, N, 3) calibrated
    visibs = data_cal["visibs"]  # (T, N)
    depths = data_cal["depths"]  # (T, H_inf, W_inf)

    # Use original intrinsics + coords for 2D projection (calibrated ones don't project correctly)
    coords_orig = data_orig["coords"]  # (T, N, 3) uncalibrated
    K_orig = data_orig["intrinsics"][0]  # (3, 3)
    E_orig = data_orig["extrinsics"][0]  # (4, 4)

    T, N, _ = coords.shape
    _, H_inf, W_inf = depths.shape

    mask_data = np.load(args.gripper_mask)
    gripper_mask_full = mask_data["mask"]  # (N_frames, 1, H_orig, W_orig)
    H_orig, W_orig = gripper_mask_full.shape[2], gripper_mask_full.shape[3]

    print(f"Tracking: {T} frames, {N} points")
    print(f"Gripper mask: {gripper_mask_full.shape}")
    print(f"Inference res: {H_inf}x{W_inf}, original: {H_orig}x{W_orig}")

    # --- Resize gripper mask (first frame) to inference resolution ---
    # to figure out which query points belong to the gripper
    gripper_mask_0 = gripper_mask_full[0, 0]  # (H_orig, W_orig)
    gripper_mask_resized = cv2.resize(
        gripper_mask_0.astype(np.uint8), (W_inf, H_inf),
        interpolation=cv2.INTER_NEAREST
    ).astype(bool)

    # --- Find which query points are inside the gripper mask ---
    # Project original (uncalibrated) 3D coords at frame 0 to image plane
    # using original intrinsics (these project correctly to inference resolution)
    c0 = coords_orig[0]  # (N, 3)
    c0h = np.hstack([c0, np.ones((N, 1))])  # (N, 4)
    cam = (E_orig @ c0h.T).T[:, :3]  # (N, 3) camera frame
    proj = (K_orig @ cam.T).T  # (N, 3)
    px = (proj[:, 0] / proj[:, 2]).astype(int)
    py = (proj[:, 1] / proj[:, 2]).astype(int)

    # Check which projected points fall within gripper mask
    in_bounds = (px >= 0) & (px < W_inf) & (py >= 0) & (py < H_inf)
    in_gripper = np.zeros(N, dtype=bool)
    in_gripper[in_bounds] = gripper_mask_resized[py[in_bounds], px[in_bounds]]

    n_gripper = in_gripper.sum()
    print(f"Gripper points: {n_gripper}/{N}")

    if n_gripper < 3:
        print("ERROR: need at least 3 gripper points for rigid body transform")
        return

    # --- Extract gripper points per frame ---
    gripper_coords = coords[:, in_gripper, :]  # (T, n_gripper, 3)
    gripper_visibs = visibs[:, in_gripper]  # (T, n_gripper)

    # TAPIP3D marks a point "visible" only when its confidence sigmoid
    # crosses vis_threshold=0.9. On very short clips (~7 frames) the model
    # never reaches that threshold and returns visibs=all-False, which would
    # make the per-frame rigid fit degenerate to identity. Detect that case
    # and fall back to treating every gripper point as always visible.
    if not gripper_visibs.any():
        print("WARNING: visibs is all-False (likely short-clip threshold "
              "artifact from TAPIP3D). Falling back to treating every "
              "gripper point as visible.")
        gripper_visibs = np.ones_like(gripper_visibs, dtype=bool)

    # --- Compute rigid-body transform for each frame relative to frame 0 ---
    P0 = gripper_coords[0]  # (n_gripper, 3) reference
    rotations = np.zeros((T, 3, 3))
    translations = np.zeros((T, 3))
    residuals = np.zeros(T)

    for t in range(T):
        Pt = gripper_coords[t]  # (n_gripper, 3)
        vis = gripper_visibs[t]  # (n_gripper,)

        # Use only visible points in both frames
        valid = vis & gripper_visibs[0]
        if valid.sum() < 3:
            print(f"  frame {t}: too few visible points ({valid.sum()}), using identity")
            rotations[t] = np.eye(3)
            translations[t] = np.zeros(3)
            continue

        R, tvec = fit_rigid_transform(P0[valid], Pt[valid])
        rotations[t] = R
        translations[t] = tvec

        # Compute residual
        transformed = (R @ P0[valid].T).T + tvec
        res = np.sqrt(((transformed - Pt[valid]) ** 2).sum(axis=1)).mean()
        residuals[t] = res

    print(f"Mean residual: {residuals.mean()*100:.2f} cm")
    print(f"Max residual:  {residuals.max()*100:.2f} cm")

    # --- Save trajectory ---
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        rotations=rotations,        # (T, 3, 3)
        translations=translations,  # (T, 3)
        residuals=residuals,         # (T,)
        gripper_coords=gripper_coords,  # (T, n_gripper, 3)
        gripper_point_indices=np.where(in_gripper)[0],
    )
    print(f"Saved trajectory -> {output_path}")

    # --- Overlay video: project axes onto original video frames ---
    # Use ORIGINAL (uncalibrated) coords for projection since calibrated coords
    # have a broken offset. The transforms (R, t) are still valid as relative transforms.
    gripper_coords_orig = coords_orig[:, in_gripper, :]
    centroid_0_orig = gripper_coords_orig[0].mean(axis=0)
    P0_orig = gripper_coords_orig[0]
    axis_len_3d = 0.08  # 8cm axes in 3D

    # Recompute transforms using original coords (same R, just different scale for t)
    R_orig = np.zeros((T, 3, 3))
    t_orig = np.zeros((T, 3))
    for t in range(T):
        Pt_o = gripper_coords_orig[t]
        vis = gripper_visibs[t] & gripper_visibs[0]
        if vis.sum() >= 3:
            R_orig[t], t_orig[t] = fit_rigid_transform(P0_orig[vis], Pt_o[vis])
        else:
            R_orig[t] = np.eye(3)

    # Read original video
    video_frames = iio.imread(args.video, plugin="pyav")  # (T_full, H, W, 3)
    T_full, H_vid, W_vid, _ = video_frames.shape

    # Scale intrinsics from inference res to video res
    scale_w = (W_vid - 1) / (W_inf - 1)
    scale_h = (H_vid - 1) / (H_inf - 1)
    K_vid = K_orig.copy()
    K_vid[0, :] *= scale_w
    K_vid[1, :] *= scale_h

    overlay_frames = []
    colors_bgr = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # X=red, Y=green, Z=blue in BGR

    for t_track in range(T):
        t_vid = t_track * args.subsample_factor
        if t_vid >= T_full:
            t_vid = T_full - 1
        frame = video_frames[t_vid].copy()

        # Apply transform to centroid in original coords
        R_t = R_orig[t_track]
        t_t = t_orig[t_track]
        center = R_t @ centroid_0_orig + t_t

        # Project center to image
        center_h = np.append(center, 1.0)
        cam_center = (E_orig @ center_h)[:3]
        px_center = K_vid @ cam_center
        cx, cy = int(px_center[0] / px_center[2]), int(px_center[1] / px_center[2])

        # Project axes endpoints
        for i, color in enumerate(colors_bgr):
            axis_end = center + R_t[:, i] * axis_len_3d
            axis_end_h = np.append(axis_end, 1.0)
            cam_end = (E_orig @ axis_end_h)[:3]
            px_end = K_vid @ cam_end
            ex, ey = int(px_end[0] / px_end[2]), int(px_end[1] / px_end[2])
            cv2.arrowedLine(frame, (cx, cy), (ex, ey), color, 4, tipLength=0.2)

        # Draw center dot
        cv2.circle(frame, (cx, cy), 7, (255, 255, 255), -1)
        cv2.circle(frame, (cx, cy), 7, (0, 0, 0), 2)

        # Frame label
        cv2.putText(frame, f"f{t_track}", (cx + 12, cy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
        cv2.putText(frame, f"f{t_track}", (cx + 12, cy - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)

        overlay_frames.append(frame)

    overlay_path = Path(args.overlay_output)
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(overlay_path), np.stack(overlay_frames),
                fps=max(1, 30 // args.subsample_factor), codec="libx264", plugin="pyav")
    print(f"Saved overlay video -> {overlay_path}")

    # --- Visualization ---
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")

    # Plot full trajectory (translations = gripper centroid position)
    centroids = np.array([gripper_coords[t].mean(axis=0) for t in range(T)])
    ax.plot(centroids[:, 0], centroids[:, 1], centroids[:, 2],
            "k-", linewidth=1.5, alpha=0.6, label="trajectory")
    ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2],
               c=np.arange(T), cmap="coolwarm", s=20, zorder=5)

    # Pick 5 keyframes: start, end, 3 evenly spaced in between
    if T >= 5:
        keyframes = [0,
                     T // 4,
                     T // 2,
                     3 * T // 4,
                     T - 1]
    else:
        keyframes = list(range(T))

    # Draw orientation axes at keyframes
    axis_len = 0.03  # 3cm axes
    colors_axes = ["red", "green", "blue"]  # X, Y, Z
    for kf in keyframes:
        c = centroids[kf]
        R = rotations[kf]
        for i, color in enumerate(colors_axes):
            direction = R[:, i] * axis_len
            ax.quiver(c[0], c[1], c[2],
                      direction[0], direction[1], direction[2],
                      color=color, linewidth=2, arrow_length_ratio=0.2)
        ax.text(c[0], c[1], c[2], f" f{kf}", fontsize=8, color="black")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title("Gripper Trajectory (camera frame)\nAxes: R=X, G=Y, B=Z")

    # Equal aspect ratio
    all_pts = centroids
    mid = all_pts.mean(axis=0)
    max_range = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() / 2 + 0.02
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    ax.legend()
    plt.tight_layout()

    vis_path = Path(args.vis_output)
    vis_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(vis_path, dpi=150, bbox_inches="tight")
    print(f"Saved visualization -> {vis_path}")

    # Print trajectory summary
    print(f"\n--- Trajectory Summary ---")
    print(f"  frames: {T}")
    print(f"  gripper points: {n_gripper}")
    total_dist = np.sqrt(((centroids[1:] - centroids[:-1]) ** 2).sum(axis=1)).sum()
    print(f"  total path length: {total_dist*100:.1f} cm")
    print(f"  start -> end distance: {np.linalg.norm(centroids[-1] - centroids[0])*100:.1f} cm")
    for kf in keyframes:
        r = residuals[kf]
        t_vec = translations[kf]
        print(f"  frame {kf}: t=[{t_vec[0]:.4f}, {t_vec[1]:.4f}, {t_vec[2]:.4f}], residual={r*100:.2f}cm")


if __name__ == "__main__":
    main()

"""
How to run:

    python /workspace/force-aware-video-generation/extract_gripper_trajectory.py \
        --calibrated tracking/calibrated_result.npz \
        --original tracking/result.npz \
        --gripper-mask masks/gripper.npz \
        --output tracking/gripper_trajectory.npz \
        --vis-output overlays/gripper_trajectory.png
"""
