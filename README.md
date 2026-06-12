# Force-Aware Video Generation

Pipeline for analyzing manipulation videos: extracts gripper trajectory, contact forces, and audio loudness from RGB-D video, all in the robot base frame.

## Pipeline Steps

| Step | Name | Server/Subprocess | Description |
|------|------|-------------------|-------------|
| 1 | `extract_frame` | local | Extract first frame from video |
| 2 | `molmopoint` | server :8765 | Locate object A and object B in the first frame using MolmoPoint |
| 3 | `overlay` | local | Draw detected points on the first frame |
| 4 | `sam2` | server :8767 | SAM2 video segmentation for object A and object B (point prompt) |
| 5 | `gripper` | subprocess | Detect gripper bounding box + SAM2 segmentation (box prompt) |
| 6 | `tapip3d` | subprocess | 3D point tracking within masked regions using TAPIP3D |
| 7 | `calibrate` | subprocess | Align TAPIP3D depth estimates with ground-truth depth sensor data (optional vertical-tilt correction) |
| 8 | `gripper_pose` | subprocess | AprilTag camera-to-base calibration + gripper 6DoF trajectory extraction |
| 9 | `contact` | subprocess | Detect per-frame contact between object A and object B (normals + centers) |
| 10 | `base_transform` | subprocess | Transform gripper trajectory and contact normals from camera frame to robot base frame |
| 11 | `sam_audio` | server :8766 | SAM-Audio target-audio separation guided by a text prompt and a SAM2 mask |
| 12 | `loudness` | local | Per-frame LUFS loudness analysis on the SAM-Audio target wav |
| 13 | `assemble_pkl` | local | Assemble trajectory, contact forces, and loudness into a single `pipeline_outputs.pkl` |

### VRAM-aware server management

The pipeline manages server lifetimes so only one large model is resident on the GPU at a time:

- After step 2, `molmopoint` receives `POST /shutdown` and exits, freeing VRAM for TAPIP3D (step 6).
- Before step 11, the pipeline launches `sam_audio_server.py` on demand (env `sam-audio`) and waits for it to become ready on `127.0.0.1:8766`.
- `start_servers.sh` therefore only starts `molmopoint` and `sam2`; `sam-audio` is started on demand by the pipeline.

## Setup

### Prerequisites

The following conda environments are required:

| Environment | Used by |
|-------------|---------|
| `base` | pipeline.py, calibrate_depth.py, detect_contact.py, transform_to_base.py, analyze_loudness.py |
| `molmopoint` | molmopoint_server.py |
| `sam2` | sam2_server.py |
| `sam-audio` | sam_audio_server.py (auto-launched by pipeline at step 11) |
| `gripper_det` | detect_gripper.py |
| `tapip3d` | run_tapip3d.py |

### Model and external repo installs

This repository does not vendor external model repositories. Install the model
packages/checkpoints in their own conda environments, then point the pipeline at
the local installs with environment variables when needed.

| Component | Expected install |
|-----------|------------------|
| MolmoPoint | Install in the `molmopoint` conda environment. `molmopoint_server.py` loads `allenai/MolmoPoint-8B` by default, or `MOLMOPOINT_MODEL` if set. |
| SAM2 | Install the SAM2 repo/package in the `sam2` conda environment and download the SAM2 checkpoint. Set `SAM2_CHECKPOINT` if the checkpoint is not at `$SAM2_DIR/checkpoints/sam2_hiera_large.pt`. |
| SAM-Audio | Install in the `sam-audio` conda environment. `sam_audio_server.py` loads `facebook/sam-audio-large` by default, or `SAM_AUDIO_MODEL` if set. |
| TAPIP3D | Install the TAPIP3D repo in the `tapip3d` conda environment and download its checkpoint. Set `TAPIP3D_DIR` if it is not at `/workspace/TAPIP3D`. |
| Gripper Detector | Clone/install [`Dantong88/Gripper_detector`](https://github.com/Dantong88/Gripper_detector) in the `gripper_det` conda environment. Set `GRIPPER_DETECTOR_DIR` if it is not at `/workspace/Gripper_detector`. |

Useful path variables:

| Variable | Used by | Default |
|----------|---------|---------|
| `SAM2_DIR` | SAM2 checkpoint lookup | installed `sam2` package parent |
| `SAM2_CONFIG_DIR` | SAM2 Hydra config lookup | installed `sam2/configs` package directory |
| `SAM2_CHECKPOINT` | SAM2 model weights | `$SAM2_DIR/checkpoints/sam2_hiera_large.pt` |
| `TAPIP3D_DIR` | TAPIP3D source repo and checkpoint lookup | `/workspace/TAPIP3D` |
| `MEGASAM_INFERENCE` | MegaSAM inference script used by TAPIP3D depth estimation | TAPIP3D's default MegaSAM inference script location |
| `GRIPPER_DETECTOR_DIR` | Gripper detector config and checkpoint lookup | `/workspace/Gripper_detector` |

## Usage

### 1. Start servers

```bash
bash start_servers.sh
```

This starts MolmoPoint (:8765) and SAM2 (:8767). Wait for all servers to print "ready" before running the pipeline. `Ctrl+C` cleanly terminates all children.

SAM-Audio (:8766) is **not** started by this script — the pipeline spawns it on demand (after MolmoPoint has been shut down) so they never occupy the GPU simultaneously.

### 2. Run pipeline

```bash
python pipeline.py \
    /path/to/capture_folder \
    --object-a "yellow peeler" \
    --object-b "white radish"
```

The capture folder must contain:
- `video.mp4` - input video
- `depth.npy` - depth data from depth sensor
- `april_tag_image.png` - AprilTag calibration image

### 3. Resume from a specific step

```bash
python pipeline.py \
    /path/to/capture_folder \
    --object-a "yellow peeler" \
    --object-b "white radish" \
    --start-from gripper
```

Skipped steps load results from the previous `pipeline_result.json`.

### Pipeline options

| Flag | Default | Description |
|------|---------|-------------|
| `--start-from` | `extract_frame` | Resume from this step (see the pipeline step table above) |
| `--subsample-factor` | 6 | TAPIP3D: keep every Nth frame |
| `--grid-spacing` | 8 | TAPIP3D: query point density within masks |
| `--vertical-tilt` | off | Fit depth offset as a linear function of pixel row to cancel the top-biased-far / bottom-biased-near tilt in monocular depth |
| `--sam-audio-description` | `"the sound of {object_a} and {object_b}"` | Text prompt for SAM-Audio separation |
| `--sam-audio-mask` | `union` | Which SAM2 mask guides SAM-Audio: `none`, `object_a`, `object_b`, `gripper`, or `union` (object_a ∪ object_b ∪ gripper) |

## Outputs

All outputs are saved in the capture folder:

```
capture_folder/
  pipeline_result.json          # All paths + timings
  pipeline_outputs.pkl          # Final PKL (trajectory + forces + loudness)
  T_robot_camera.json           # Camera-to-base transform from AprilTag
  overlays/
    first_frame.png             # First frame of the video
    points.png                  # Object A (red) + B (blue) points
    gripper.png                 # Gripper bounding boxes (green)
    depth_calibration.png       # Depth calibration visualization
    gripper_trajectory.png      # Gripper trajectory (camera frame)
    gripper_pose.mp4            # Gripper pose overlay on video
    gripper_base_3d.png         # 3D trajectory + force vectors (base frame)
    gripper_base_top.png        # Top view (XY)
    gripper_base_front.png      # Front view (XZ)
    gripper_base_side.png       # Side view (YZ)
    contact.mp4                 # Contact detection overlay on video
    loudness.png                # LUFS + linearized loudness plot
  masks/
    object_a.npz                # Object A video mask (bool, [N,1,H,W])
    object_b.npz                # Object B video mask
    gripper.npz                 # Gripper video mask
  tracking/
    result.npz                  # TAPIP3D raw 3D tracking
    calibrated_result.npz       # Depth-calibrated tracking
    gripper_trajectory.npz      # Gripper trajectory (camera frame)
    gripper_trajectory_base.npz # Gripper trajectory (base frame)
    contact.npz                 # Per-frame contact detection results
  audio/
    video_target.wav            # SAM-Audio: separated target audio (prompt-matched)
    video_residual.wav          # SAM-Audio: residual (everything else)
    loudness.npz                # Per-frame LUFS + linearized loudness (computed on video_target.wav)
  masks/
    sam_audio_union.npz         # object_a ∪ object_b ∪ gripper mask, only when --sam-audio-mask=union
```

### PKL format (`pipeline_outputs.pkl`)

The final PKL contains per-frame trajectory, contact forces, and audio loudness:

```python
{
    "fps": 24.1,                  # Video frame rate
    "frame_step": 6,              # Subsample factor
    "num_frames": 25,             # Number of tracking frames
    "frames": [
        {
            "frame_index": 0,
            "time_sec": 0.0,
            "pose_matrix_4x4_base_rel_to_frame0": np.array((4,4)),  # Gripper pose in base frame
            "raw_forces_before_gating": [                            # Empty list if no contact
                {
                    "center_xyz_base": np.array((3,)),     # Contact center (base frame)
                    "direction_xyz_base": np.array((3,)),   # Contact normal (base frame)
                    "num_pairs": 60,                        # Number of contacting point pairs
                    "mean_pair_distance_m": 0.003,          # Mean distance of close pairs
                    "importance_score": 12000.0,             # num_pairs * 200
                }
            ],
            "original_audio_lufs": -48.3,                  # LUFS loudness
            "original_audio_linear_loudness": 4.5,          # Linearized loudness
        },
        ...
    ]
}
```

## Servers

Each server loads its model once and stays running for repeated queries.

| Server | Port | Endpoint | Input | Output |
|--------|------|----------|-------|--------|
| MolmoPoint | 8765 | POST /infer | image_path, prompt | points |
| SAM2 | 8767 | POST /segment | video_path, points/box, output_path | mask .npz |
| SAM-Audio | 8766 | POST /separate | video_path, description, mask_path, output_dir | target.wav + residual.wav |

All three servers also accept `POST /shutdown`, which the pipeline uses to free GPU VRAM between stages.

## File Structure

```
force-aware-video-generation/
  pipeline.py              # Main pipeline (13 steps)
  start_servers.sh         # Launch molmopoint + sam2 servers
  molmopoint_server.py     # MolmoPoint server (:8765)
  molmopoint_client.py     # MolmoPoint standalone client
  sam2_server.py           # SAM2 server (:8767)
  sam_audio_server.py      # SAM-Audio server (:8766, launched on demand)
  sam_audio_client.py      # SAM-Audio standalone client
  detect_gripper.py        # Gripper detection (subprocess)
  run_tapip3d.py           # TAPIP3D tracking (subprocess)
  calibrate_depth.py       # Depth calibration (supports --vertical-tilt)
  apriltag_board_pose.py   # AprilTag camera-to-base calibration (Umeyama, partial-tag tolerant)
  extract_gripper_trajectory.py  # Gripper 6DoF trajectory extraction
  detect_contact.py        # Contact detection between objects
  transform_to_base.py     # Camera-to-base frame transform
  analyze_loudness.py      # Audio loudness analysis
  visualize_pointcloud.py  # Point-cloud visualization helper
```
