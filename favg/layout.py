"""CaptureLayout: the single source of truth for every file the pipeline
reads from / writes to inside a capture folder.

This mirrors the "Outputs" table in the README; if you add a path here,
document it there.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class CaptureLayout:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root).resolve()

    # --- inputs ---
    @property
    def raw_video(self):        return self.root / "video.mp4"
    @property
    def video(self):            return self.root / "video_truncated.mp4"
    @property
    def depth(self):            return self.root / "depth.npy"
    @property
    def apriltag_image(self):   return self.root / "april_tag_image.png"

    # --- output dirs ---
    @property
    def overlays_dir(self):     return self.root / "overlays"
    @property
    def masks_dir(self):        return self.root / "masks"
    @property
    def tracking_dir(self):     return self.root / "tracking"
    @property
    def audio_dir(self):        return self.root / "audio"

    # --- top-level results ---
    @property
    def result_json(self):      return self.root / "pipeline_result.json"
    @property
    def pkl(self):              return self.root / "pipeline_outputs.pkl"
    @property
    def t_robot_camera(self):   return self.root / "T_robot_camera.json"
    @property
    def points_json(self):      return self.root / "points.json"
    @property
    def gripper_boxes(self):    return self.root / "gripper_boxes.json"

    # --- overlays ---
    @property
    def first_frame(self):      return self.overlays_dir / "first_frame.png"
    @property
    def points_overlay(self):   return self.overlays_dir / "points.png"
    @property
    def gripper_overlay(self):  return self.overlays_dir / "gripper.png"
    @property
    def depth_calib_vis(self):  return self.overlays_dir / "depth_calibration.png"
    @property
    def gripper_traj_vis(self): return self.overlays_dir / "gripper_trajectory.png"
    @property
    def gripper_pose_mp4(self): return self.overlays_dir / "gripper_pose.mp4"
    @property
    def gripper_base_vis(self): return self.overlays_dir / "gripper_base.png"
    @property
    def contact_mp4(self):      return self.overlays_dir / "contact.mp4"
    @property
    def loudness_plot(self):    return self.overlays_dir / "loudness.png"

    # --- masks ---
    @property
    def mask_a(self):           return self.masks_dir / "object_a.npz"
    @property
    def mask_b(self):           return self.masks_dir / "object_b.npz"
    @property
    def mask_gripper(self):     return self.masks_dir / "gripper.npz"
    @property
    def sam_audio_union_mask(self): return self.masks_dir / "sam_audio_union.npz"

    # --- tracking ---
    @property
    def tracking(self):         return self.tracking_dir / "result.npz"
    @property
    def calibrated(self):       return self.tracking_dir / "calibrated_result.npz"
    @property
    def gripper_traj(self):     return self.tracking_dir / "gripper_trajectory.npz"
    @property
    def gripper_traj_base(self): return self.tracking_dir / "gripper_trajectory_base.npz"
    @property
    def contact(self):          return self.tracking_dir / "contact.npz"

    # --- audio ---
    @property
    def sam_audio_target(self):   return self.audio_dir / "video_target.wav"
    @property
    def sam_audio_residual(self): return self.audio_dir / "video_residual.wav"
    @property
    def loudness(self):           return self.audio_dir / "loudness.npz"

    def mkdirs(self):
        for d in (self.overlays_dir, self.masks_dir, self.tracking_dir):
            d.mkdir(exist_ok=True)
