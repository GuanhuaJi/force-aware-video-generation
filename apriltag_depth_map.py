#!/usr/bin/env python3
"""Build a sparse depth map from detected AprilTags in a single image.

For each detected tag the script:
  1. Recovers the tag's 3D pose (rotation R, translation t) in camera frame.
  2. Rasterizes the tag quadrilateral in pixel space.
  3. For each pixel inside the quad, intersects the back-projected camera
     ray with the tag's 3D plane (normal = R[:, 2], origin = t) and writes
     that intersection's z-coordinate into the output depth map.

Pixels outside every detected tag are left as 0 (invalid). The result is
consumed by calibrate_depth.py (via --depth-gt) as a sparse ground-truth
depth reference — no external depth sensor needed.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from pupil_apriltags import Detector

FX_DEFAULT = 897.8701171875
FY_DEFAULT = 898.3770141601562
CX_DEFAULT = 656.6795654296875
CY_DEFAULT = 374.52691650390625
TAG_SIZE_DEFAULT = 0.06
FAMILY = "tag36h11"


def compute_tag_depth_map(img, fx, fy, cx, cy, tag_size):
    """Detect AprilTags and return an (H, W) depth map (0 outside tags)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = img.shape[:2]
    detector = Detector(families=FAMILY, quad_decimate=1.0, quad_sigma=0.0,
                        refine_edges=1, decode_sharpening=0.25)
    detections = detector.detect(
        gray, estimate_tag_pose=True,
        camera_params=(fx, fy, cx, cy), tag_size=tag_size,
    )
    fallback_scale = 1.0
    if len(detections) < 3:
        # Tiny tags relative to image — retry on 3x-upscaled + CLAHE'd image.
        # Pose comes back already in the original camera frame because we
        # scale intrinsics by the same factor; only `corners` are in
        # upscaled pixel space and get rescaled back below.
        print(f"detected {len(detections)} tag(s) on native image — "
              f"retrying with 3x upscale + CLAHE", file=sys.stderr, flush=True)
        fallback_scale = 3.0
        gray_up = cv2.resize(gray, (W * 3, H * 3), interpolation=cv2.INTER_CUBIC)
        gray_up = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray_up)
        detections = detector.detect(
            gray_up, estimate_tag_pose=True,
            camera_params=(fx * fallback_scale, fy * fallback_scale,
                           cx * fallback_scale, cy * fallback_scale),
            tag_size=tag_size,
        )
    depth_map = np.zeros((H, W), dtype=np.float32)
    tag_infos = []
    for d in detections:
        R = np.asarray(d.pose_R)
        t = np.asarray(d.pose_t).reshape(3)
        n = R[:, 2]  # tag normal in camera frame
        corners_2d = (np.asarray(d.corners, dtype=np.float32) / fallback_scale).reshape(4, 2)

        quad_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillConvexPoly(quad_mask, corners_2d.astype(np.int32), 1)
        ys, xs = np.where(quad_mask > 0)
        if len(xs) == 0:
            continue

        u = xs.astype(np.float64)
        v = ys.astype(np.float64)
        rx = (u - cx) / fx
        ry = (v - cy) / fy
        # For ray direction (rx, ry, 1), intersection parameter t* satisfies
        #   n · (t* * ray - t) = 0  =>  t* = (n · t) / (n · ray)
        # Depth at pixel = (t* * ray).z = t* * 1 = t*.
        n_dot_t = float(n @ t)
        n_dot_ray = n[0] * rx + n[1] * ry + n[2]
        valid = np.abs(n_dot_ray) > 1e-6
        depth = np.zeros_like(n_dot_ray, dtype=np.float32)
        depth[valid] = (n_dot_t / n_dot_ray[valid]).astype(np.float32)
        keep = (depth > 0) & (depth < 10.0)
        depth_map[ys[keep], xs[keep]] = depth[keep]
        tag_infos.append((int(d.tag_id), float(t[2])))
    return depth_map, tag_infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="image file to detect tags in")
    ap.add_argument("--output", required=True, help="output depth .npy (H, W)")
    ap.add_argument("--fx", type=float, default=FX_DEFAULT)
    ap.add_argument("--fy", type=float, default=FY_DEFAULT)
    ap.add_argument("--cx", type=float, default=CX_DEFAULT)
    ap.add_argument("--cy", type=float, default=CY_DEFAULT)
    ap.add_argument("--tag-size", type=float, default=TAG_SIZE_DEFAULT)
    args = ap.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        raise FileNotFoundError(args.image)

    depth_map, tag_infos = compute_tag_depth_map(
        img, args.fx, args.fy, args.cx, args.cy, args.tag_size,
    )
    valid_px = int((depth_map > 0).sum())
    print(f"detected {len(tag_infos)} tag(s); {valid_px} sparse depth pixels filled",
          file=sys.stderr)
    for tid, tz in tag_infos:
        print(f"  tag {tid}: z={tz:.4f} m", file=sys.stderr)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, depth_map)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
