#!/usr/bin/env python3
"""Detect the 2x3 AprilTag board and compute T_robot_camera."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from pupil_apriltags import Detector

FX, FY = 897.8701171875, 898.3770141601562
CX, CY = 656.6795654296875, 374.52691650390625
TAG_SIZE = 0.06
FAMILY = "tag36h11"
ROBOT_OFFSET_M = 0.15
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)

# Known 2x3 AprilTag board layout. Values are unitless (col, row) indices in
# the board's own frame (tag +X = right, tag +Y = up). The exact spacing is
# recovered at fit time, so only relative positions matter here.
#   top row (board +y):    5   4   3
#   bottom row (board -y): 2   1   0
TAG_LAYOUT = {
    0: (+1, -1), 1: ( 0, -1), 2: (-1, -1),
    3: (+1, +1), 4: ( 0, +1), 5: (-1, +1),
}


def fit_board_pose(detections):
    """Fit the rigid board pose from AprilTag detections via Umeyama.

    Given each detected tag's 3D center (pose_t) in camera frame and its
    known position on the board (via TAG_LAYOUT), solve for the rigid
    transform that takes board-frame points to camera-frame points.
    Returns (R_board, t_board) where t_board is the board center in
    camera frame. Needs at least 3 detected+known tags.
    """
    layout_pts, cam_pts = [], []
    for d in detections:
        if d.tag_id not in TAG_LAYOUT:
            continue
        col, row = TAG_LAYOUT[d.tag_id]
        layout_pts.append([float(col), float(row), 0.0])
        cam_pts.append(np.asarray(d.pose_t, dtype=float).reshape(3))
    if len(layout_pts) < 3:
        raise RuntimeError(
            f"need at least 3 known tags, got {len(layout_pts)} "
            f"(detected ids: {sorted(d.tag_id for d in detections)})")
    layout_pts = np.asarray(layout_pts)
    cam_pts = np.asarray(cam_pts)

    mu_b = layout_pts.mean(axis=0)
    mu_c = cam_pts.mean(axis=0)
    bc = layout_pts - mu_b
    cc = cam_pts - mu_c
    H = bc.T @ cc / len(bc)
    U, D, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R_board = Vt.T @ S @ U.T
    var_b = (bc ** 2).sum() / len(bc)
    scale = (D * np.diag(S)).sum() / var_b if var_b > 0 else 1.0
    t_board = mu_c - scale * R_board @ mu_b
    return R_board, t_board


def average_rotation(rotations):
    mean = np.mean(np.stack(rotations), axis=0)
    u, _, vt = np.linalg.svd(mean)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def tag_to_display(r):
    # display: +X = tag+X, +Y = tag+Z (outward normal), +Z = -tag+Y
    return np.column_stack((r[:, 0], r[:, 2], -r[:, 1]))


def display_to_robot(r):
    # robot_x = +display_z, robot_y = -display_x, robot_z = -display_y
    return np.column_stack((r[:, 2], -r[:, 0], -r[:, 1]))


def make_transform(r, t):
    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = t
    return T


def invert_transform(T):
    r, t = T[:3, :3], T[:3, 3]
    return make_transform(r.T, -r.T @ t)


def draw_axes(img, origin, rot, scale, thickness=2):
    pts3d = np.array([origin,
                      origin + rot[:, 0] * scale,
                      origin + rot[:, 1] * scale,
                      origin + rot[:, 2] * scale])
    pts2d, _ = cv2.projectPoints(pts3d, np.zeros(3), np.zeros(3), K, np.zeros(4))
    pts2d = pts2d.reshape(-1, 2).round().astype(int)
    o = tuple(pts2d[0])
    cv2.line(img, o, tuple(pts2d[1]), (0, 0, 255), thickness, cv2.LINE_AA)
    cv2.line(img, o, tuple(pts2d[2]), (0, 255, 0), thickness, cv2.LINE_AA)
    cv2.line(img, o, tuple(pts2d[3]), (255, 0, 0), thickness, cv2.LINE_AA)


_detector = None


def get_detector():
    """Module-level singleton: reused across captures in batch mode, and
    avoids pupil_apriltags' known destructor segfault on locals."""
    global _detector
    if _detector is None:
        _detector = Detector(families=FAMILY, quad_decimate=1.0, quad_sigma=0.0,
                             refine_edges=1, decode_sharpening=0.25)
    return _detector


def detect_robust(gray):
    """Detect tags, escalating preprocessing when the plain image fails.

    Small/overexposed boards often detect 0 tags at native resolution; cubic
    upscaling + CLAHE recovers them. Pose is estimated on the processed image
    with intrinsics scaled by the same factor, which is equivalent under the
    pinhole model, so pose_t/pose_R stay metric. Returns (detections, scale).
    """
    detector = get_detector()
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    attempts = [(1, False), (1, True), (2, True), (4, True)]
    best = ([], 1)
    for scale, use_clahe in attempts:
        g = gray if scale == 1 else cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if use_clahe:
            g = clahe.apply(g)
        dets = detector.detect(
            g, estimate_tag_pose=True,
            camera_params=(FX * scale, FY * scale, CX * scale, CY * scale),
            tag_size=TAG_SIZE)
        known = [d for d in dets if d.tag_id in TAG_LAYOUT]
        print(f"  attempt scale={scale} clahe={use_clahe}: "
              f"{len(dets)} tag(s) ids={sorted(d.tag_id for d in dets)}",
              file=sys.stderr, flush=True)
        if len(known) > len(best[0]):
            best = (dets, scale)
        if len(known) >= 3:
            return dets, scale
    return best


def run(image, output_json=None):

    image_path = Path(image)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detections, det_scale = detect_robust(gray)
    detected_ids = sorted(d.tag_id for d in detections)
    # To stderr so we don't pollute the JSON-on-stdout contract that
    # pipeline.py's wrapper relies on.
    print(f"detected {len(detections)} tag(s): ids={detected_ids}",
          file=sys.stderr, flush=True)

    # Recover board pose using whichever tags were actually seen. Uses the
    # known tag layout so the board center is correct even when some tags
    # (e.g. behind a gripper) are missing. Still averages per-tag rotations
    # for the display-frame rotation, because tag-pose rotation estimates
    # are usually more precise than position-only fits.
    R_board_pos, board_center = fit_board_pose(detections)
    rots = [np.asarray(d.pose_R) for d in detections]
    board_r_display = tag_to_display(average_rotation(rots))
    robot_center = board_center - board_r_display[:, 2] * ROBOT_OFFSET_M
    robot_r = display_to_robot(board_r_display)

    T_camera_robot = make_transform(robot_r, robot_center)
    T_robot_camera = invert_transform(T_camera_robot)

    vis = img.copy()
    for d in detections:
        corners = np.asarray(d.corners) / det_scale  # back to native-res coords
        cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 255, 0), 2)
        draw_axes(vis, np.asarray(d.pose_t).reshape(3),
                  tag_to_display(np.asarray(d.pose_R)), TAG_SIZE * 0.5)
    draw_axes(vis, board_center, board_r_display, TAG_SIZE * 0.6, 3)
    draw_axes(vis, robot_center, robot_r, TAG_SIZE * 0.75, 3)

    result_json = json.dumps({"T_robot_camera": T_robot_camera.tolist()}, indent=2)

    out_json = image_path.with_name(f"{image_path.stem}_T_robot_camera.json")
    out_overlay = image_path.with_name(f"{image_path.stem}_overlay.png")
    out_json.write_text(result_json)
    cv2.imwrite(str(out_overlay), vis)
    if output_json:
        Path(output_json).write_text(result_json)

    print(result_json)
    print(f"JSON: {out_json}")
    print(f"Overlay: {out_overlay}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--output-json", default=None,
                    help="also write {'T_robot_camera': ...} to this path "
                         "(the pipeline's result contract)")
    args = ap.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
