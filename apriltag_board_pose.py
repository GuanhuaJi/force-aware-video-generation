#!/usr/bin/env python3
"""Detect the 2x3 AprilTag board and compute T_robot_camera."""

import argparse
import json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    args = ap.parse_args()

    image_path = Path(args.image)
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    detector = Detector(families=FAMILY, quad_decimate=1.0, quad_sigma=0.0,
                        refine_edges=1, decode_sharpening=0.25)
    detections = detector.detect(gray, estimate_tag_pose=True,
                                 camera_params=(FX, FY, CX, CY), tag_size=TAG_SIZE)
    if len(detections) != 6:
        raise RuntimeError(f"Expected 6 tags, got {len(detections)}")

    centers = np.stack([np.asarray(d.pose_t).reshape(3) for d in detections])
    rots = [np.asarray(d.pose_R) for d in detections]
    board_center = centers.mean(axis=0)
    board_r_display = tag_to_display(average_rotation(rots))
    robot_center = board_center - board_r_display[:, 2] * ROBOT_OFFSET_M
    robot_r = display_to_robot(board_r_display)

    T_camera_robot = make_transform(robot_r, robot_center)
    T_robot_camera = invert_transform(T_camera_robot)

    vis = img.copy()
    for d in detections:
        cv2.polylines(vis, [np.asarray(d.corners, dtype=np.int32)], True, (0, 255, 0), 2)
        draw_axes(vis, np.asarray(d.pose_t).reshape(3),
                  tag_to_display(np.asarray(d.pose_R)), TAG_SIZE * 0.5)
    draw_axes(vis, board_center, board_r_display, TAG_SIZE * 0.6, 3)
    draw_axes(vis, robot_center, robot_r, TAG_SIZE * 0.75, 3)

    out_json = image_path.with_name(f"{image_path.stem}_T_robot_camera.json")
    out_overlay = image_path.with_name(f"{image_path.stem}_overlay.png")
    out_json.write_text(json.dumps({"T_robot_camera": T_robot_camera.tolist()}, indent=2))
    cv2.imwrite(str(out_overlay), vis)

    print(json.dumps({"T_robot_camera": T_robot_camera.tolist()}, indent=2))
    print(f"JSON: {out_json}")
    print(f"Overlay: {out_overlay}")


if __name__ == "__main__":
    main()
