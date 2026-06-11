#!/usr/bin/env python3
"""Transform gripper trajectory from camera frame to robot base frame.

Applies T_robot_camera (from AprilTag calibration) to convert the
camera-frame gripper trajectory to base-frame trajectory.

Outputs:
  - trajectory .npz with per-frame R, t in base frame
  - 4 visualization PNGs: 3D view + X/Y/Z orthographic views
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np


def rotation_y(angle_rad):
    """Right-handed rotation matrix around base-frame +Y."""
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ])


def camera_z_base_x_axis_angle(R_robot_camera):
    """Smallest angle between camera +Z and base +/-X, in radians."""
    camera_z_in_base = R_robot_camera[:, 2]
    camera_z_in_base = camera_z_in_base / np.linalg.norm(camera_z_in_base)
    cos_directed = float(np.clip(camera_z_in_base[0], -1.0, 1.0))
    return float(np.arccos(abs(cos_directed))), cos_directed, camera_z_in_base


def draw_trajectory(ax, centroids, rotations, keyframes, title, axis_len=0.03):
    """Draw trajectory with orientation axes at keyframes."""
    T = len(centroids)

    ax.plot(centroids[:, 0], centroids[:, 1], centroids[:, 2],
            "k-", linewidth=1.5, alpha=0.6, label="trajectory")
    sc = ax.scatter(centroids[:, 0], centroids[:, 1], centroids[:, 2],
                    c=np.arange(T), cmap="coolwarm", s=20, zorder=5)

    colors_axes = ["red", "green", "blue"]  # X, Y, Z
    for kf in keyframes:
        c = centroids[kf]
        R = rotations[kf]
        for i, color in enumerate(colors_axes):
            d = R[:, i] * axis_len
            ax.quiver(c[0], c[1], c[2], d[0], d[1], d[2],
                      color=color, linewidth=2, arrow_length_ratio=0.2)
        ax.text(c[0], c[1], c[2], f" f{kf}", fontsize=8)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)

    # Equal aspect
    mid = centroids.mean(axis=0)
    max_range = (centroids.max(axis=0) - centroids.min(axis=0)).max() / 2 + 0.02
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    ax.legend()


def draw_2d_view(ax, centroids, keyframes, axis1, axis2, label1, label2, title,
                 axis_labels=("X", "Y", "Z")):
    """Draw 2D orthographic projection of trajectory (no orientation axes)."""
    # The third axis (not shown) — label its value at keyframes
    third_axis = ({0, 1, 2} - {axis1, axis2}).pop()
    third_label = axis_labels[third_axis]

    ax.plot(centroids[:, axis1], centroids[:, axis2], "k-", linewidth=1.5, alpha=0.6)
    ax.scatter(centroids[:, axis1], centroids[:, axis2],
               c=np.arange(len(centroids)), cmap="coolwarm", s=20, zorder=5)

    for kf in keyframes:
        c = centroids[kf]
        ax.plot(c[axis1], c[axis2], "ko", markersize=6, zorder=6)
        ax.text(c[axis1], c[axis2],
                f" f{kf} ({c[axis1]:.3f}, {c[axis2]:.3f}, {third_label}={c[third_axis]:.3f})",
                fontsize=7, va="bottom")

    ax.set_xlabel(f"{label1} (m)")
    ax.set_ylabel(f"{label2} (m)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectory", required=True, help="camera-frame gripper_trajectory.npz")
    ap.add_argument("--contact", default="", help="camera-frame contact.npz (optional)")
    ap.add_argument("--t-robot-camera", required=True, help="T_robot_camera JSON from apriltag")
    ap.add_argument("--output", required=True, help="output base-frame trajectory .npz")
    ap.add_argument("--vis-output", required=True, help="output visualization .png (base name, will create 4 files)")
    ap.add_argument(
        "--rotate-base-trajectory-x-camera-z-angle",
        action="store_true",
        help=(
            "deprecated alias for --rotate-base-trajectory-y-camera-z-angle"
        ),
    )
    ap.add_argument(
        "--rotate-base-trajectory-y-camera-z-angle",
        action="store_true",
        help=(
            "after transforming to base frame, rotate base-frame trajectory "
            "counterclockwise around +base Y by the acute angle between "
            "camera +Z and base X."
        ),
    )
    args = ap.parse_args()

    # --- Load data ---
    traj = np.load(args.trajectory)
    R_cam = traj["rotations"]  # (T, 3, 3)
    t_cam = traj["translations"]  # (T, 3)
    gripper_coords_cam = traj["gripper_coords"]  # (T, n_gripper, 3)
    residuals = traj["residuals"]

    with open(args.t_robot_camera) as f:
        T_robot_camera = np.array(json.load(f)["T_robot_camera"])  # (4, 4)

    R_rc = T_robot_camera[:3, :3]  # rotation: camera -> robot base
    t_rc = T_robot_camera[:3, 3]   # translation: camera -> robot base

    T_frames = len(R_cam)
    print(f"Frames: {T_frames}")
    print(f"T_robot_camera:\n{T_robot_camera}")

    # --- Transform trajectory to base frame ---
    # Camera-frame transform for frame t: T_cam_t = [R_cam_t, t_cam_t]
    # This maps points from frame 0's camera coords to frame t's camera coords.
    # In base frame: T_base_t = T_robot_camera @ T_cam_t @ T_camera_robot
    T_camera_robot = np.linalg.inv(T_robot_camera)

    R_base = np.zeros_like(R_cam)
    t_base = np.zeros_like(t_cam)
    for i in range(T_frames):
        T_cam_i = np.eye(4)
        T_cam_i[:3, :3] = R_cam[i]
        T_cam_i[:3, 3] = t_cam[i]
        T_base_i = T_robot_camera @ T_cam_i @ T_camera_robot
        R_base[i] = T_base_i[:3, :3]
        t_base[i] = T_base_i[:3, 3]

    # Transform gripper point cloud to base frame
    gripper_coords_base = np.zeros_like(gripper_coords_cam)
    for i in range(T_frames):
        pts = gripper_coords_cam[i]  # (n, 3)
        pts_h = np.hstack([pts, np.ones((len(pts), 1))])  # (n, 4)
        pts_base = (T_robot_camera @ pts_h.T).T[:, :3]
        gripper_coords_base[i] = pts_base

    centroids_base = gripper_coords_base.mean(axis=1)  # (T, 3)
    centroids_rel = centroids_base - centroids_base[0:1]  # relative to frame 0 (frame 0 = origin)

    # --- Transform contact normals to base frame ---
    contact_normals_base = None
    contact_flags = None
    contact_centers_base = None
    if args.contact and Path(args.contact).exists():
        contact_data = np.load(args.contact)
        contact_flags = contact_data["contact_flags"]  # (T_contact,)
        contact_normals_cam = contact_data["contact_normals"]  # (T_contact, 3)
        contact_centers_cam = contact_data["contact_centers_3d"]  # (T_contact, 3)

        # Normals are direction vectors: rotate only (no translation)
        contact_normals_base = (R_rc @ contact_normals_cam.T).T
        # Centers are 3D points: full transform
        centers_h = np.hstack([contact_centers_cam, np.ones((len(contact_centers_cam), 1))])
        contact_centers_base = (T_robot_camera @ centers_h.T).T[:, :3]

        n_contact = contact_flags.sum()
        print(f"Contact normals transformed: {n_contact} contact frames")

    rotate_base_trajectory_y = (
        args.rotate_base_trajectory_y_camera_z_angle
        or args.rotate_base_trajectory_x_camera_z_angle
    )
    trajectory_y_rotation_deg = 0.0
    trajectory_y_rotation_angle_deg = 0.0
    trajectory_y_rotation_matrix = np.eye(3)
    if rotate_base_trajectory_y:
        axis_angle_rad, cos_directed, camera_z_in_base = camera_z_base_x_axis_angle(R_rc)
        rotate_rad = axis_angle_rad
        trajectory_y_rotation_matrix = rotation_y(rotate_rad)
        trajectory_y_rotation_deg = float(np.rad2deg(rotate_rad))
        trajectory_y_rotation_angle_deg = float(np.rad2deg(axis_angle_rad))

        t_base = (trajectory_y_rotation_matrix @ t_base.T).T
        gripper_coords_base = np.einsum(
            "ij,tnj->tni", trajectory_y_rotation_matrix, gripper_coords_base
        )
        if contact_normals_base is not None:
            contact_centers_base = (trajectory_y_rotation_matrix @ contact_centers_base.T).T
        centroids_base = gripper_coords_base.mean(axis=1)
        centroids_rel = centroids_base - centroids_base[0:1]

        print(
            "Applied base-frame trajectory Y rotation: "
            f"{trajectory_y_rotation_deg:.6f} deg counterclockwise "
            f"(acute camera +Z vs base X angle {trajectory_y_rotation_angle_deg:.6f} deg, "
            f"directed cos={cos_directed:.6f}, camera_z_base={camera_z_in_base})"
        )

    # --- Keyframes ---
    if T_frames >= 5:
        keyframes = [0, T_frames // 4, T_frames // 2, 3 * T_frames // 4, T_frames - 1]
    else:
        keyframes = list(range(T_frames))

    # --- Save ---
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict = dict(
        rotations=R_base,
        translations=t_base,
        centroids=centroids_base,
        gripper_coords=gripper_coords_base,
        residuals=residuals,
        T_robot_camera=T_robot_camera,
        trajectory_y_rotation_enabled=rotate_base_trajectory_y,
        trajectory_y_rotation_deg=trajectory_y_rotation_deg,
        trajectory_y_rotation_angle_deg=trajectory_y_rotation_angle_deg,
        trajectory_y_rotation_matrix=trajectory_y_rotation_matrix,
    )
    if contact_normals_base is not None:
        save_dict["contact_flags"] = contact_flags
        save_dict["contact_normals"] = contact_normals_base
        save_dict["contact_centers"] = contact_centers_base
    np.savez(output_path, **save_dict)
    print(f"Saved base-frame trajectory -> {output_path}")

    # --- Visualization 1: 3D view ---
    vis_base = Path(args.vis_output)
    vis_base.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")
    draw_trajectory(ax, centroids_rel, R_base, keyframes,
                    "Gripper Displacement + Contact Forces (relative to frame 0)\nAxes: R=X, G=Y, B=Z, Orange=Force")

    # Draw contact force vectors at gripper trajectory positions
    if contact_flags is not None and contact_flags.any():
        force_arrow_len = 0.03  # 3cm arrows
        for t in range(min(len(contact_flags), len(centroids_rel))):
            if not contact_flags[t]:
                continue
            n = contact_normals_base[t]
            if np.linalg.norm(n) < 1e-6:
                continue
            g = centroids_rel[t]  # draw at gripper position
            ax.quiver(g[0], g[1], g[2],
                      n[0] * force_arrow_len, n[1] * force_arrow_len, n[2] * force_arrow_len,
                      color="orange", linewidth=2.5, arrow_length_ratio=0.25)
        # Legend entry
        ax.quiver([], [], [], [], [], [], color="orange", linewidth=2.5, label="contact force")
        ax.legend()

    plt.tight_layout()
    path_3d = vis_base.parent / f"{vis_base.stem}_3d{vis_base.suffix}"
    plt.savefig(path_3d, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved 3D view -> {path_3d}")

    # --- Visualization 2-4: orthographic views ---
    # Compute a uniform square window across all 3 axes
    margin = 0.03
    mid = centroids_rel.mean(axis=0)
    half = (centroids_rel.max(axis=0) - centroids_rel.min(axis=0)).max() / 2 + margin

    views = [
        (0, 1, "\u0394X", "\u0394Y", "Top view (looking down Z)"),
        (0, 2, "\u0394X", "\u0394Z", "Front view (looking down Y)"),
        (1, 2, "\u0394Y", "\u0394Z", "Side view (looking down X)"),
    ]
    view_names = ["top", "front", "side"]

    for (a1, a2, l1, l2, title), vname in zip(views, view_names):
        fig, ax = plt.subplots(figsize=(8, 8))
        draw_2d_view(ax, centroids_rel, keyframes, a1, a2, l1, l2, title)

        # Draw contact force vectors at gripper positions on 2D views
        if contact_flags is not None and contact_flags.any():
            arrow_len = 0.02
            for t in range(min(len(contact_flags), len(centroids_rel))):
                if not contact_flags[t]:
                    continue
                n = contact_normals_base[t]
                if np.linalg.norm(n) < 1e-6:
                    continue
                g = centroids_rel[t]
                ax.annotate("", xy=(g[a1] + n[a1] * arrow_len, g[a2] + n[a2] * arrow_len),
                            xytext=(g[a1], g[a2]),
                            arrowprops=dict(arrowstyle="-|>", color="orange", lw=2))

        # Uniform square window
        ax.set_xlim(mid[a1] - half, mid[a1] + half)
        ax.set_ylim(mid[a2] - half, mid[a2] + half)
        ax.set_aspect("equal")

        plt.tight_layout()
        path_view = vis_base.parent / f"{vis_base.stem}_{vname}{vis_base.suffix}"
        plt.savefig(path_view, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved {vname} view -> {path_view}")

    # --- Summary ---
    total_dist = np.sqrt(((centroids_rel[1:] - centroids_rel[:-1]) ** 2).sum(axis=1)).sum()
    print(f"\n--- Base Frame Trajectory Summary ---")
    print(f"  frames: {T_frames}")
    print(f"  frame 0 absolute pos: [{centroids_base[0, 0]:.4f}, {centroids_base[0, 1]:.4f}, {centroids_base[0, 2]:.4f}]")
    print(f"  total path length: {total_dist*100:.1f} cm")
    print(f"  start -> end: {np.linalg.norm(centroids_rel[-1])*100:.1f} cm")
    for kf in keyframes:
        c = centroids_rel[kf]
        print(f"  frame {kf}: displacement=[{c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f}]")


if __name__ == "__main__":
    main()

"""
How to run:

    python /workspace/force-aware-video-generation/transform_to_base.py \
        --trajectory tracking/gripper_trajectory.npz \
        --t-robot-camera april_tag_image_T_robot_camera.json \
        --output tracking/gripper_trajectory_base.npz \
        --vis-output overlays/gripper_base
"""
