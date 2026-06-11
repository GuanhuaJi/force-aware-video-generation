#!/usr/bin/env python3
"""Detect contact between object A and object B using depth-based point clouds.

For each frame:
1. 2D pre-filter: dilate masks, check overlap
2. Back-project candidate pixels to 3D using depth + intrinsics
3. Find nearest pairs (A->B) in 3D
4. If enough pairs < 5mm -> contact detected
5. Compute contact normal (avg A->B vector for pairs < 10mm)
Outputs:
  - contact .npz with per-frame contact status, normals, pair counts
  - overlay .mp4 with contact normal arrow on video
"""

import argparse
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np
from scipy.spatial import cKDTree


def back_project(mask, depth, K):
    """Back-project masked pixels to 3D using depth and intrinsics.

    Returns: points (N, 3) in camera frame.
    """
    ys, xs = np.where(mask & (depth > 0))
    if len(xs) == 0:
        return np.zeros((0, 3)), np.zeros((0, 2), dtype=int)

    d = depth[ys, xs]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x3d = (xs - cx) / fx * d
    y3d = (ys - cy) / fy * d
    points = np.stack([x3d, y3d, d], axis=-1)
    pixels = np.stack([xs, ys], axis=-1)
    return points, pixels


def sampled_mask_index(mask_num_frames, depth_num_frames, frame_idx, subsample_factor):
    if mask_num_frames == depth_num_frames:
        return frame_idx
    return min(frame_idx * subsample_factor, mask_num_frames - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrated", required=True, help="calibrated_result.npz")
    ap.add_argument("--mask-a", required=True, help="object A mask .npz")
    ap.add_argument("--mask-b", required=True, help="object B mask .npz")
    ap.add_argument("--video", required=True, help="original video.mp4")
    ap.add_argument("--output", required=True, help="output contact .npz")
    ap.add_argument("--overlay-output", required=True, help="output overlay .mp4")
    ap.add_argument("--plot-output", default=None,
                    help="optional path for per-frame contact-stats plot .png")
    ap.add_argument("--subsample-factor", type=int, default=6)
    ap.add_argument("--dilate-px", type=int, default=10, help="2D mask dilation in pixels")
    ap.add_argument("--contact-dist", type=float, default=0.01, help="contact threshold (m)")
    ap.add_argument("--normal-dist", type=float, default=0.01, help="normal computation threshold (m)")
    ap.add_argument("--min-pairs", type=int, default=600, help="min pairs for contact")
    args = ap.parse_args()

    # --- Load data ---
    data = np.load(args.calibrated)
    depths = data["depths"]  # (T, H_inf, W_inf)
    intrinsics = data["intrinsics"]  # (T, 3, 3)
    T, H_inf, W_inf = depths.shape

    mask_a_full = np.load(args.mask_a)["mask"]  # (N_frames, 1, H_orig, W_orig)
    mask_b_full = np.load(args.mask_b)["mask"]
    H_orig, W_orig = mask_a_full.shape[2], mask_a_full.shape[3]

    video_frames = iio.imread(args.video, plugin="pyav")  # (T_full, H, W, 3)
    T_full = len(video_frames)

    print(f"Tracking frames: {T}, video frames: {T_full}, inference res: {H_inf}x{W_inf}")
    print(f"Masks: A={mask_a_full.shape}, B={mask_b_full.shape}")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (2 * args.dilate_px + 1, 2 * args.dilate_px + 1))

    # Scale for projecting from inference res to video res
    scale_w = (W_orig - 1) / (W_inf - 1)
    scale_h = (H_orig - 1) / (H_inf - 1)

    # --- Per-frame processing ---
    contact_flags = np.zeros(T, dtype=bool)
    contact_normals = np.zeros((T, 3))
    contact_centers_3d = np.zeros((T, 3))
    contact_pair_counts = np.zeros(T, dtype=int)
    contact_mean_distances = np.zeros(T)  # mean distance of close pairs (m)
    contact_centers_2d = np.zeros((T, 2), dtype=int)  # in video resolution

    for t in range(T):
        t_vid_a = sampled_mask_index(mask_a_full.shape[0], T, t, args.subsample_factor)
        t_vid_b = sampled_mask_index(mask_b_full.shape[0], T, t, args.subsample_factor)

        # Resize masks to inference resolution
        ma = cv2.resize(mask_a_full[t_vid_a, 0].astype(np.uint8),
                        (W_inf, H_inf), interpolation=cv2.INTER_NEAREST).astype(bool)
        mb = cv2.resize(mask_b_full[t_vid_b, 0].astype(np.uint8),
                        (W_inf, H_inf), interpolation=cv2.INTER_NEAREST).astype(bool)

        # Dilate masks
        ma_dilated = cv2.dilate(ma.astype(np.uint8), kernel).astype(bool)
        mb_dilated = cv2.dilate(mb.astype(np.uint8), kernel).astype(bool)

        # Candidate points: A points in dilated B, B points in dilated A
        cand_a = ma & mb_dilated  # A pixels near B
        cand_b = mb & ma_dilated  # B pixels near A

        n_cand_a = cand_a.sum()
        n_cand_b = cand_b.sum()
        if n_cand_a == 0 or n_cand_b == 0:
            continue

        # Back-project candidates to 3D
        K = intrinsics[t]
        pts_a, pix_a = back_project(cand_a, depths[t], K)
        pts_b, pix_b = back_project(cand_b, depths[t], K)

        if len(pts_a) == 0 or len(pts_b) == 0:
            continue

        # Find nearest B for each A point
        tree_b = cKDTree(pts_b)
        dists, idxs = tree_b.query(pts_a)

        # Contact detection: pairs < contact_dist
        close = dists < args.contact_dist
        n_close = close.sum()
        contact_pair_counts[t] = n_close
        if n_close > 0:
            contact_mean_distances[t] = dists[close].mean()

        if n_close < args.min_pairs:
            continue

        # Contact confirmed
        contact_flags[t] = True

        # Compute normal from pairs < normal_dist
        normal_mask = dists < args.normal_dist
        if normal_mask.sum() == 0:
            normal_mask = close  # fallback

        vectors = pts_b[idxs[normal_mask]] - pts_a[normal_mask]  # A -> B
        normal = vectors.mean(axis=0)
        norm_len = np.linalg.norm(normal)
        if norm_len > 1e-8:
            normal = normal / norm_len
        contact_normals[t] = normal

        # Contact center: mean of A's contact points
        contact_centers_3d[t] = pts_a[normal_mask].mean(axis=0)

        # Project center to video resolution
        c3d = contact_centers_3d[t]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        px_inf = int(c3d[0] / c3d[2] * fx + cx)
        py_inf = int(c3d[1] / c3d[2] * fy + cy)
        contact_centers_2d[t] = [int(px_inf * scale_w), int(py_inf * scale_h)]

        print(f"  frame {t}: CONTACT, {n_close} pairs < {args.contact_dist*1000:.0f}mm, "
              f"normal=[{normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f}]")

    n_contact = contact_flags.sum()
    print(f"\nContact detected in {n_contact}/{T} frames")

    # --- Save results ---
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        contact_flags=contact_flags,
        contact_normals=contact_normals,
        contact_centers_3d=contact_centers_3d,
        contact_centers_2d=contact_centers_2d,
        contact_pair_counts=contact_pair_counts,
        contact_mean_distances=contact_mean_distances,
    )
    print(f"Saved contact data -> {output_path}")

    # --- Per-frame contact-stats plot (optional) ---
    if args.plot_output:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        frames_orig = np.arange(T) * args.subsample_factor
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        axes[0].fill_between(frames_orig, contact_pair_counts,
                             where=contact_flags, color="C3", alpha=0.25,
                             step="mid")
        axes[0].plot(frames_orig, contact_pair_counts, "o-", color="C3", markersize=4)
        axes[0].set_ylabel("# contact pairs")
        axes[0].set_title(f"Object A <-> Object B contact stats "
                          f"(T={T} subsampled, sub={args.subsample_factor})")
        axes[0].grid(True, alpha=0.3)
        axes[0].axhline(0, color="k", lw=0.5)
        md_plot = np.where(contact_flags, contact_mean_distances * 100.0, np.nan)
        axes[1].plot(frames_orig, md_plot, "s-", color="C0", markersize=4,
                     label="mean pair distance (contact frames)")
        axes[1].set_ylabel("mean pair dist (cm)")
        axes[1].set_xlabel("original frame index")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        plot_path = Path(args.plot_output)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=120)
        plt.close(fig)
        print(f"Saved contact stats plot -> {plot_path}")

    # --- Overlay video ---
    arrow_len_3d = 0.05  # 5cm arrow in 3D (unit normal scaled)
    overlay_frames = []

    for t in range(T):
        t_vid = t * args.subsample_factor
        if t_vid >= T_full:
            t_vid = T_full - 1
        frame = video_frames[t_vid].copy()

        if contact_flags[t]:
            cx_vid, cy_vid = contact_centers_2d[t]
            normal = contact_normals[t]
            c3d = contact_centers_3d[t]
            K = intrinsics[t]
            fx, fy, cx_k, cy_k = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

            # Arrow endpoint in 3D (unit normal * arrow_len)
            end_3d = c3d + normal * arrow_len_3d
            px_end_inf = int(end_3d[0] / end_3d[2] * fx + cx_k)
            py_end_inf = int(end_3d[1] / end_3d[2] * fy + cy_k)
            ex_vid = int(px_end_inf * scale_w)
            ey_vid = int(py_end_inf * scale_h)

            # Draw arrow (A -> B direction, yellow)
            cv2.arrowedLine(frame, (cx_vid, cy_vid), (ex_vid, ey_vid),
                            (0, 255, 255), 4, tipLength=0.25)
            cv2.circle(frame, (cx_vid, cy_vid), 6, (0, 255, 255), -1)
            cv2.circle(frame, (cx_vid, cy_vid), 6, (0, 0, 0), 2)

            cv2.putText(frame, "CONTACT", (cx_vid + 12, cy_vid - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        overlay_frames.append(frame)

    overlay_path = Path(args.overlay_output)
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(overlay_path), np.stack(overlay_frames),
                fps=max(1, 30 // args.subsample_factor), codec="libx264", plugin="pyav")
    print(f"Saved overlay video -> {overlay_path}")


if __name__ == "__main__":
    main()

"""
How to run:

    python /workspace/force-aware-video-generation/detect_contact.py \
        --calibrated tracking/calibrated_result.npz \
        --mask-a masks/object_a.npz \
        --mask-b masks/object_b.npz \
        --video video.mp4 \
        --output tracking/contact.npz \
        --overlay-output overlays/contact.mp4 \
        --subsample-factor 6
"""
