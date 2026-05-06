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
# Dex-hand robot base offset from board center, in the BOARD plane.
#   along the BLUE  axis (display +Z): 19 cm
#   along the RED   axis (display +X):  9 cm
# Green (display +Y) = outward board normal — robot stays on the board plane,
# so green offset is 0.
BLUE_OFFSET_M = 0.20
RED_OFFSET_M = 0.06
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]], dtype=np.float64)

# Known 2x3 AprilTag board layout. Values are unitless (col, row) coords in
# the board's own frame (tag +X = right, tag +Y = up). The aspect ratio
# between row and col spacing must match the physical board so Umeyama's
# uniform-scale fit doesn't get biased.
# Dex board: 3 columns wide, 2 rows tall, **equal horizontal and vertical
# spacing**, so adjacent rows are 1 unit apart (NOT 2 like the gripper
# board's layout).
#   top row (board +y):    5   4   3
#   bottom row (board -y): 2   1   0
TAG_LAYOUT = {
    0: (+1, -0.5), 1: (0, -0.5), 2: (-1, -0.5),
    3: (+1, +0.5), 4: (0, +0.5), 5: (-1, +0.5),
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


def tag_to_robot(r):
    # Requested dex base frame:
    #   base +X = tag +Z
    #   base +Y = tag +X
    #   base +Z = tag +Y
    return np.column_stack((r[:, 2], r[:, 0], r[:, 1]))


def make_transform(r, t):
    T = np.eye(4)
    T[:3, :3] = r
    T[:3, 3] = t
    return T


def invert_transform(T):
    r, t = T[:3, :3], T[:3, 3]
    return make_transform(r.T, -r.T @ t)


def project_axes(origin, rot, scale, camera_matrix):
    pts3d = np.array([origin,
                      origin + rot[:, 0] * scale,
                      origin + rot[:, 1] * scale,
                      origin + rot[:, 2] * scale])
    pts2d, _ = cv2.projectPoints(pts3d, np.zeros(3), np.zeros(3), camera_matrix, np.zeros(4))
    return pts2d.reshape(-1, 2)


def draw_axes(img, pts2d, offset=(0, 0), thickness=2):
    pts2d = np.round(pts2d + np.asarray(offset, dtype=float)).astype(int)
    o = tuple(pts2d[0])
    cv2.line(img, o, tuple(pts2d[1]), (0, 0, 255), thickness, cv2.LINE_AA)
    cv2.line(img, o, tuple(pts2d[2]), (0, 255, 0), thickness, cv2.LINE_AA)
    cv2.line(img, o, tuple(pts2d[3]), (255, 0, 0), thickness, cv2.LINE_AA)


def make_padded_overlay_canvas(img, projected_points, margin=40):
    h, w = img.shape[:2]
    if projected_points:
        pts = np.concatenate(projected_points, axis=0)
        min_xy = np.floor(pts.min(axis=0) - margin).astype(int)
        max_xy = np.ceil(pts.max(axis=0) + margin).astype(int)
    else:
        min_xy = np.array([0, 0], dtype=int)
        max_xy = np.array([w - 1, h - 1], dtype=int)

    min_x = min(0, int(min_xy[0]))
    min_y = min(0, int(min_xy[1]))
    max_x = max(w - 1, int(max_xy[0]))
    max_y = max(h - 1, int(max_xy[1]))
    offset = np.array([-min_x, -min_y], dtype=int)
    canvas_w = max_x - min_x + 1
    canvas_h = max_y - min_y + 1

    if canvas_w == w and canvas_h == h:
        return img.copy(), offset

    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=img.dtype)
    canvas[offset[1]:offset[1] + h, offset[0]:offset[0] + w] = img
    return canvas, offset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--fx", type=float, default=FX)
    ap.add_argument("--fy", type=float, default=FY)
    ap.add_argument("--cx", type=float, default=CX)
    ap.add_argument("--cy", type=float, default=CY)
    ap.add_argument("--blue-offset-m", type=float, default=BLUE_OFFSET_M,
                    help="meters along the board's BLUE (+Z display) axis "
                         f"to the robot base origin (default {BLUE_OFFSET_M}).")
    ap.add_argument("--red-offset-m", type=float, default=RED_OFFSET_M,
                    help="meters along the board's RED (+X display) axis "
                         f"to the robot base origin (default {RED_OFFSET_M}).")
    args = ap.parse_args()
    blue_offset_m = args.blue_offset_m
    red_offset_m = args.red_offset_m
    camera_params = (args.fx, args.fy, args.cx, args.cy)
    camera_matrix = np.array(
        [[args.fx, 0, args.cx], [0, args.fy, args.cy], [0, 0, 1]],
        dtype=np.float64,
    )

    image_path = Path(args.image)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector = Detector(families=FAMILY, quad_decimate=1.0, quad_sigma=0.0,
                        refine_edges=1, decode_sharpening=0.25)
    detections = detector.detect(gray, estimate_tag_pose=True,
                                 camera_params=camera_params, tag_size=TAG_SIZE)
    fallback_scale = 1.0
    if len(detections) < 3:
        # Tiny tags relative to image — retry on 3x-upscaled + CLAHE'd image.
        # Pose comes back already in metric / camera frame because we feed
        # the detector intrinsics scaled by the same factor; only `corners`
        # are in upscaled pixel space and need rescaling before drawing.
        print(f"detected {len(detections)} tag(s) on native image — "
              f"retrying with 3x upscale + CLAHE",
              file=sys.stderr, flush=True)
        fallback_scale = 3.0
        H, W = gray.shape
        gray_up = cv2.resize(gray, (W * 3, H * 3), interpolation=cv2.INTER_CUBIC)
        gray_up = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray_up)
        detections = detector.detect(
            gray_up, estimate_tag_pose=True,
            camera_params=(args.fx * fallback_scale, args.fy * fallback_scale,
                           args.cx * fallback_scale, args.cy * fallback_scale),
            tag_size=TAG_SIZE,
        )
    detected_ids = sorted(d.tag_id for d in detections)
    # To stderr so we don't pollute the JSON-on-stdout contract that
    # pipeline.py's wrapper relies on.
    print(f"detected {len(detections)} tag(s): ids={detected_ids}"
          + (f"  (fallback scale={fallback_scale}x)" if fallback_scale != 1.0 else ""),
          file=sys.stderr, flush=True)

    # Recover board pose using whichever tags were actually seen. Uses the
    # known tag layout so the board center is correct even when some tags
    # (e.g. behind a hand) are missing. Still averages per-tag rotations
    # for the display-frame rotation, because tag-pose rotation estimates
    # are usually more precise than position-only fits.
    R_board_pos, board_center = fit_board_pose(detections)
    rots = [np.asarray(d.pose_R) for d in detections]
    board_r_tag = average_rotation(rots)
    board_r_display = tag_to_display(board_r_tag)
    # Dex-hand offset: along board RED (+X) and BLUE (+Z) axes (in the board plane).
    robot_center = (board_center
                    + board_r_display[:, 0] * red_offset_m
                    + board_r_display[:, 2] * blue_offset_m)
    robot_r = tag_to_robot(board_r_tag)

    T_camera_robot = make_transform(robot_r, robot_center)
    T_robot_camera = invert_transform(T_camera_robot)

    tag_corners = [(np.asarray(d.corners) / fallback_scale) for d in detections]
    tag_axes = [
        project_axes(
            np.asarray(d.pose_t).reshape(3),
            np.asarray(d.pose_R),
            TAG_SIZE * 0.5,
            camera_matrix,
        )
        for d in detections
    ]
    board_axes = project_axes(board_center, board_r_display, TAG_SIZE * 0.6, camera_matrix)
    robot_axes = project_axes(robot_center, robot_r, TAG_SIZE * 0.75, camera_matrix)
    projected_points = [*tag_corners, *tag_axes, board_axes, robot_axes]

    vis, offset = make_padded_overlay_canvas(img, projected_points)
    for d in detections:
        corners = np.round((np.asarray(d.corners) / fallback_scale) + offset).astype(np.int32)
        cv2.polylines(vis, [corners],
                      True, (0, 255, 0), 2)
    for pts in tag_axes:
        draw_axes(vis, pts, offset, 2)
    draw_axes(vis, board_axes, offset, 3)
    draw_axes(vis, robot_axes, offset, 3)

    out_json = image_path.with_name(f"{image_path.stem}_T_robot_camera.json")
    out_overlay = image_path.with_name(f"{image_path.stem}_overlay.png")
    out_json.write_text(json.dumps({"T_robot_camera": T_robot_camera.tolist()}, indent=2))
    cv2.imwrite(str(out_overlay), vis)

    print(json.dumps({"T_robot_camera": T_robot_camera.tolist()}, indent=2))
    print(f"JSON: {out_json}")
    print(f"Overlay: {out_overlay}")


if __name__ == "__main__":
    main()
