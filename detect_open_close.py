#!/usr/bin/env python3
"""Detect gripper open/close per frame from two SAM2 per-point masks.

Approach:
  - For each subsampled frame, back-project the masked pixels of each mask
    using the calibrated dense depth + intrinsics into a 3D point cloud.
  - cKDTree nearest-neighbor on the smaller cloud, query with the larger.
  - Per-frame min distance = closest distance between the two clouds.
  - Apply a NaN-safe rolling median (window = --smooth-window, odd; 1
    disables) to min_dist to suppress single-frame outliers.
  - Hysteresis state machine: OPEN->CLOSE when smoothed < threshold-m
    (default 5 cm); CLOSE->OPEN when smoothed > open-threshold-m
    (default close + 1 cm = 6 cm). State held in the dead band.
  - Smooth window defaults to 3.
  - NaN handling: pixel count = 0 in either mask -> NaN min_dist; is_open
    is forward-filled from the last valid frame (defaults to True if the
    very first frame is unmeasurable).

Outputs:
  - .npz: min_dist (T,), min_dist_smoothed (T,), is_open (T,) bool,
          ptsA (T,) int, ptsB (T,) int, threshold_m float,
          smooth_window int, sub int
  - optional .png: time-series plot
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree


def sampled_mask_index(mask_num_frames, depth_num_frames, frame_idx, subsample_factor):
    if mask_num_frames == depth_num_frames:
        return frame_idx
    return min(frame_idx * subsample_factor, mask_num_frames - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrated", required=True,
                    help="calibrated_result.npz (must have depths, intrinsics, "
                         "subsample_factor)")
    ap.add_argument("--mask-pt0", required=True, help="first SAM2 mask .npz")
    ap.add_argument("--mask-pt1", required=True, help="second SAM2 mask .npz")
    ap.add_argument("--output", required=True, help="output .npz")
    ap.add_argument("--plot-output", default=None,
                    help="optional plot .png path")
    ap.add_argument("--overlay-input", default=None,
                    help="optional input mp4 (e.g. contact.mp4 from step 9) to "
                         "stamp open/close labels onto frame-by-frame")
    ap.add_argument("--overlay-output", default=None,
                    help="optional output mp4 path; required if --overlay-input "
                         "is given")
    ap.add_argument("--threshold-m", type=float, default=0.05,
                    help="OPEN->CLOSE threshold in meters (default 0.05 = 5 cm)")
    ap.add_argument("--open-threshold-m", type=float, default=None,
                    help="CLOSE->OPEN threshold in meters; defaults to "
                         "--threshold-m + 0.01. Hysteresis band: state stays "
                         "the same while min_dist is between the two.")
    ap.add_argument("--smooth-window", type=int, default=3,
                    help="rolling median window over min_dist before "
                         "thresholding; must be odd, 1 disables smoothing "
                         "(default 3)")
    args = ap.parse_args()
    if args.smooth_window < 1 or args.smooth_window % 2 == 0:
        raise SystemExit("--smooth-window must be a positive odd integer")
    close_thresh = float(args.threshold_m)
    open_thresh = (float(args.open_threshold_m)
                   if args.open_threshold_m is not None
                   else close_thresh + 0.01)
    if open_thresh < close_thresh:
        raise SystemExit("--open-threshold-m must be >= --threshold-m")

    cal = np.load(args.calibrated)
    depths = cal["depths"]
    intr = cal["intrinsics"]
    sub = int(cal["subsample_factor"])
    T_sub, H_inf, W_inf = depths.shape

    mA = np.load(args.mask_pt0)["mask"]
    mB = np.load(args.mask_pt1)["mask"]
    if mA.ndim == 4: mA = mA[:, 0]
    if mB.ndim == 4: mB = mB[:, 0]
    T_full = mA.shape[0]
    print(f"depths: {depths.shape}, masks: {mA.shape}, sub: {sub}, "
          f"hysteresis: close<{close_thresh*100:.1f}cm, open>{open_thresh*100:.1f}cm")

    min_dist = np.full(T_sub, np.nan)
    ptsA = np.zeros(T_sub, dtype=int)
    ptsB = np.zeros(T_sub, dtype=int)

    for t in range(T_sub):
        t_orig = sampled_mask_index(T_full, T_sub, t, sub)
        K = intr[t]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        mA_t = cv2.resize(mA[t_orig].astype(np.uint8), (W_inf, H_inf),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        mB_t = cv2.resize(mB[t_orig].astype(np.uint8), (W_inf, H_inf),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
        d_t = depths[t]
        valid_d = d_t > 0
        ys_A, xs_A = np.where(mA_t & valid_d)
        ys_B, xs_B = np.where(mB_t & valid_d)
        ptsA[t] = len(ys_A); ptsB[t] = len(ys_B)
        if len(ys_A) == 0 or len(ys_B) == 0:
            continue
        z_A = d_t[ys_A, xs_A]
        cloud_A = np.stack([(xs_A - cx) / fx * z_A,
                            (ys_A - cy) / fy * z_A,
                            z_A], axis=1)
        z_B = d_t[ys_B, xs_B]
        cloud_B = np.stack([(xs_B - cx) / fx * z_B,
                            (ys_B - cy) / fy * z_B,
                            z_B], axis=1)
        if len(cloud_A) <= len(cloud_B):
            tree = cKDTree(cloud_A); src = cloud_B
        else:
            tree = cKDTree(cloud_B); src = cloud_A
        d, _ = tree.query(src, k=1)
        min_dist[t] = float(d.min())

    # Smooth min_dist with a rolling median (NaN-safe) to suppress single-
    # frame outliers before thresholding.
    if args.smooth_window > 1:
        half = args.smooth_window // 2
        min_dist_smoothed = np.full_like(min_dist, np.nan)
        for t in range(T_sub):
            lo = max(0, t - half)
            hi = min(T_sub, t + half + 1)
            win = min_dist[lo:hi]
            valid = win[~np.isnan(win)]
            if len(valid) > 0:
                min_dist_smoothed[t] = float(np.median(valid))
    else:
        min_dist_smoothed = min_dist.copy()

    # Hysteresis state machine on the smoothed signal:
    #   OPEN -> CLOSE only when min_dist < close_thresh
    #   CLOSE -> OPEN only when min_dist > open_thresh
    #   between the two, hold the previous state
    # NaN or near-zero min_dist (SAM2 mask drift artifact) -> forward-fill.
    ZERO_EPS = 1e-6
    is_open = np.ones(T_sub, dtype=bool)
    last = True
    for t in range(T_sub):
        d = min_dist_smoothed[t]
        if np.isnan(d) or d <= ZERO_EPS:
            pass  # forward-fill (state unchanged)
        elif last:  # currently OPEN
            if d < close_thresh:
                last = False
        else:  # currently CLOSE
            if d > open_thresh:
                last = True
        is_open[t] = last

    # Print
    print()
    print(f"{'t':>3} {'frame':>5} {'raw_cm':>8} {'smooth_cm':>10} "
          f"{'state':>6} {'ptsA':>6} {'ptsB':>6}")
    for t in range(T_sub):
        rd = f"{min_dist[t]*100:8.2f}" if not np.isnan(min_dist[t]) else "     nan"
        sd = f"{min_dist_smoothed[t]*100:10.2f}" if not np.isnan(min_dist_smoothed[t]) else "       nan"
        state = "OPEN" if is_open[t] else "CLOSE"
        print(f"{t:>3} {t*sub:>5} {rd} {sd} {state:>6} {ptsA[t]:>6} {ptsB[t]:>6}")
    print()
    print(f"OPEN frames: {is_open.sum()}/{T_sub}, "
          f"CLOSE frames: {(~is_open).sum()}/{T_sub}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out,
             min_dist=min_dist,
             min_dist_smoothed=min_dist_smoothed,
             is_open=is_open,
             ptsA=ptsA, ptsB=ptsB,
             threshold_m=np.float32(close_thresh),
             open_threshold_m=np.float32(open_thresh),
             smooth_window=np.int64(args.smooth_window),
             sub=np.int64(sub))
    print(f"saved -> {out}")

    if args.plot_output:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        frames = np.arange(T_sub) * sub
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        axes[0].plot(frames, min_dist * 100, "o-", color="C0", markersize=3,
                     alpha=0.4, label="raw")
        axes[0].plot(frames, min_dist_smoothed * 100, "s-", color="C0",
                     markersize=4,
                     label=f"smoothed (w={args.smooth_window})")
        axes[0].axhline(close_thresh * 100, color="C3", ls="--",
                        label=f"close < {close_thresh*100:.1f} cm")
        axes[0].axhline(open_thresh * 100, color="C2", ls="--",
                        label=f"open > {open_thresh*100:.1f} cm")
        # Shade CLOSE regions
        for t in range(T_sub):
            if not is_open[t]:
                axes[0].axvspan(frames[t] - sub / 2, frames[t] + sub / 2,
                                color="C3", alpha=0.12)
        axes[0].set_ylabel("min distance (cm)")
        axes[0].set_title(f"Gripper open/close: min 3D dist between two SAM2 masks  "
                          f"(hysteresis {close_thresh*100:.1f}/{open_thresh*100:.1f} cm, "
                          f"median window={args.smooth_window})")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(frames, ptsA, "o-", color="C3", markersize=4, label="mask pt0 px")
        axes[1].plot(frames, ptsB, "s-", color="C0", markersize=4, label="mask pt1 px")
        axes[1].set_xlabel("original frame index")
        axes[1].set_ylabel("# valid pixels")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plot_path = Path(args.plot_output)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(plot_path, dpi=120)
        plt.close(fig)
        print(f"plot -> {plot_path}")

    # --- Overlay onto an existing mp4 (e.g. contact.mp4) ---
    if args.overlay_input:
        if not args.overlay_output:
            raise SystemExit("--overlay-input requires --overlay-output")
        import imageio.v3 as iio
        from PIL import Image, ImageDraw, ImageFont

        def _font(size):
            for p in [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]:
                if Path(p).exists():
                    return ImageFont.truetype(p, size)
            return ImageFont.load_default()

        frames_in = list(iio.imiter(args.overlay_input, plugin="pyav"))
        meta = iio.immeta(args.overlay_input, plugin="pyav")
        fps = float(meta.get("fps") or 5.0)
        N = len(frames_in)
        if N != T_sub:
            print(f"WARNING: overlay frame count ({N}) != T_sub ({T_sub}); "
                  f"will index by min(t, T_sub-1)")

        out_frames = []
        for t, frame in enumerate(frames_in):
            ts = min(t, T_sub - 1)
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            H, W = frame.shape[:2]
            big = _font(max(36, H // 14))
            small = _font(max(18, H // 32))

            md_raw = min_dist[ts]
            md_sm = min_dist_smoothed[ts]
            if np.isnan(md_sm) and np.isnan(md_raw):
                state, color = "UNKNOWN", (200, 200, 200)
            elif is_open[ts]:
                state, color = "OPEN", (64, 220, 80)
            else:
                state, color = "CLOSE", (255, 64, 64)

            disp = md_sm if not np.isnan(md_sm) else md_raw
            disp_txt = f"{disp*100:.2f} cm" if not np.isnan(disp) else "n/a"
            main = f"{state}   ({disp_txt})"
            raw_txt = (f"raw={md_raw*100:.2f}cm" if not np.isnan(md_raw)
                       else "raw=nan")
            sub_txt = (f"frame {t}/{N-1}   "
                       f"hyst close<{close_thresh*100:.1f}/open>{open_thresh*100:.1f}cm   "
                       f"smooth=w{args.smooth_window}   {raw_txt}   "
                       f"ptsA={int(ptsA[ts])} ptsB={int(ptsB[ts])}")
            pad = 8
            bbox = draw.textbbox((10, 10), main, font=big)
            draw.rectangle((bbox[0] - pad, bbox[1] - pad,
                            bbox[2] + pad, bbox[3] + pad), fill=(0, 0, 0))
            draw.text((10, 10), main, fill=color, font=big)
            y2 = bbox[3] + pad + 6
            sb = draw.textbbox((10, y2), sub_txt, font=small)
            draw.rectangle((sb[0] - pad, sb[1] - pad // 2,
                            sb[2] + pad, sb[3] + pad // 2),
                           fill=(0, 0, 0, 200))
            draw.text((10, y2), sub_txt, fill=(255, 255, 255), font=small)
            out_frames.append(np.array(img))

        out = Path(args.overlay_output)
        out.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(str(out), out_frames, plugin="pyav",
                    codec="libx264", fps=fps)
        print(f"overlay video -> {out}")


if __name__ == "__main__":
    main()
