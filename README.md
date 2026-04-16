# Force-Aware Video Generation

Pipeline for analyzing manipulation videos: object localization, video segmentation, gripper detection, and 3D point tracking.

## Pipeline Steps

| Step | Name | Server/Subprocess | Description |
|------|------|-------------------|-------------|
| 1 | `extract_frame` | local | Extract first frame from video |
| 2 | `molmopoint` | server :8765 | Locate object A and object B in the first frame using MolmoPoint |
| 3 | `overlay` | local | Draw detected points on the first frame |
| 4 | `sam2` | server :8767 | SAM2 video segmentation for object A and object B (point prompt) |
| 5 | `gripper` | subprocess | Detect gripper bounding box + SAM2 segmentation (box prompt) |
| 6 | `tapip3d` | subprocess | 3D point tracking within masked regions using TAPIP3D |

## Setup

### Prerequisites

The following conda environments are required:

| Environment | Used by |
|-------------|---------|
| `base` | pipeline.py |
| `molmopoint` | molmopoint_server.py |
| `sam-audio` | sam_audio_server.py |
| `sam2` | sam2_server.py |
| `gripper_det` | detect_gripper.py |
| `tapip3d` | run_tapip3d.py |

### Third-party dependencies

External repos are symlinked under `third_party/`:

```
third_party/
  gripper_detector/ -> /workspace/Gripper_detector
  sam2/             -> /workspace/sam2
  tapip3d/          -> /workspace/TAPIP3D
```

MolmoPoint and SAM-Audio are pip-installed in their respective conda environments.

## Usage

### 1. Start servers

```bash
bash start_servers.sh
```

This starts MolmoPoint (:8765), SAM-Audio (:8766), and SAM2 (:8767) servers.
Wait for all servers to print "ready" before running the pipeline.

### 2. Run pipeline

```bash
python pipeline.py \
    /path/to/capture_folder \
    --object-a "yellow peeler" \
    --object-b "white radish"
```

The capture folder must contain:
- `video.mp4` - input video
- `depth.npy` - depth data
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
| `--start-from` | `extract_frame` | Resume from this step |
| `--subsample-factor` | 6 | TAPIP3D: keep every Nth frame |
| `--grid-spacing` | 8 | TAPIP3D: query point density within masks |

## Outputs

All outputs are saved in the capture folder:

| File | Description |
|------|-------------|
| `first_frame.png` | First frame of the video |
| `points_overlay.png` | First frame with object A (red) and B (blue) points |
| `gripper_overlay.png` | First frame with gripper bounding boxes (green) |
| `mask_a.npz` | Object A video mask (bool, [N,1,H,W]) |
| `mask_b.npz` | Object B video mask |
| `mask_gripper.npz` | Gripper video mask |
| `mask_a_overlay.mp4` | Object A mask overlaid on video |
| `mask_b_overlay.mp4` | Object B mask overlaid on video |
| `mask_gripper_overlay.mp4` | Gripper mask overlaid on video |
| `tracking_result.npz` | TAPIP3D 3D point tracking result |
| `pipeline_result.json` | All results + timings |

## Servers

Each server loads its model once and stays running for repeated queries.

| Server | Port | Endpoint | Input | Output |
|--------|------|----------|-------|--------|
| MolmoPoint | 8765 | POST /infer | image_path, prompt | points |
| SAM-Audio | 8766 | POST /separate | video_path, mask_path, description | target.wav, residual.wav |
| SAM2 | 8767 | POST /segment | video_path, points/box, output_path | mask .npz |

## File Structure

```
force-aware-video-generation/
  pipeline.py              # Main pipeline
  start_servers.sh         # Launch all servers
  molmopoint_server.py     # MolmoPoint server (:8765)
  molmopoint_client.py     # MolmoPoint standalone client
  sam_audio_server.py      # SAM-Audio server (:8766)
  sam_audio_client.py      # SAM-Audio standalone client
  sam2_server.py           # SAM2 server (:8767)
  detect_gripper.py        # Gripper detection (subprocess)
  run_tapip3d.py           # TAPIP3D tracking (subprocess)
  apriltag_board_pose.py   # AprilTag calibration
  third_party/             # Symlinks to external repos
```
