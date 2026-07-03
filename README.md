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
- `start_servers.sh` starts only `molmopoint` and `sam2`.
- `sam_audio_server.py` (`:8766`) is **not** started for you. Step 11 only checks that it is
  reachable and aborts with an error if it is not — you must start it yourself in a separate
  terminal (see [SAM-Audio](#sam-audio-step-11-optional)). A `launch_sam_audio_server()` helper
  exists in `pipeline.py` but is currently unused.

## Setup

The pipeline drives several models, each in its own conda env, talking over local HTTP
servers and subprocesses. Nothing below is bundled with this repo — you clone the
third-party code, download the checkpoints, and build the envs yourself.

### Conda environments

Each step runs in a specific env. The env names below are hard-coded in the code
(`conda run -n <env>` in `pipeline.py`, and explicit interpreter paths in
`start_servers.sh`), so create them with exactly these names.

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

### Environment → script map

| Environment | Used by | Notes |
|-------------|---------|-------|
| `base` | `pipeline.py`, `calibrate_depth.py`, `detect_contact.py`, `transform_to_base.py`, `analyze_loudness.py`, `apriltag_board_pose.py`, `extract_gripper_trajectory.py` | the env you launch `pipeline.py` from |
| `molmopoint` | `molmopoint_server.py` (:8765) | |
| `sam2` | `sam2_server.py` (:8767) | |
| `gripper_det` | `detect_gripper.py` (subprocess) | |
| `tapip3d` | `run_tapip3d.py` (subprocess) | |
| `sam-audio` | `sam_audio_server.py` (:8766) | optional — only for step 11; skip with `--skip-sam-audio` |

### GPU / CUDA note (Blackwell, RTX PRO 6000 etc.)

The third-party repos pin older stacks (e.g. TAPIP3D and Gripper_detector pin
`torch==2.4.1`/`cu124` and Python 3.8). Those **do not run on Blackwell (sm_120)** GPUs.
This setup was built for Blackwell using:

- Python 3.10
- `torch 2.7.0+cu128` (and matching `torchvision`/`torchaudio`)
- a per-env CUDA 12.8 toolkit (`conda install -c nvidia cuda-toolkit=12.8`) because the
  system `nvcc` is too old to compile `sm_120` kernels
- `TORCH_CUDA_ARCH_LIST=12.0` when compiling CUDA extensions

On older GPUs you can instead follow each repo's original pinned instructions.

### Third-party repositories

The external repos are **not** vendored here — clone them yourself. Their locations are
configurable via the env vars in the table above (`TAPIP3D_DIR`, `GRIPPER_DETECTOR_DIR`,
and `SAM2_DIR`, which defaults to the installed `sam2` package). They can live anywhere;
this guide clones them into `third_party/` and points the env vars there.

```bash
cd third_party
git clone https://github.com/facebookresearch/sam2.git           sam2
git clone https://github.com/Dantong88/Gripper_detector          gripper_detector
git clone --recursive https://github.com/zbw001/TAPIP3D          tapip3d
cd ..

# Point the pipeline at these clones (add to your shell profile or env):
export GRIPPER_DETECTOR_DIR="$PWD/third_party/gripper_detector"
export TAPIP3D_DIR="$PWD/third_party/tapip3d"
# SAM2 is located automatically from the installed `sam2` package (see below);
# set SAM2_DIR only if your checkpoint/config live elsewhere.
```

(`--recursive` matters for TAPIP3D: it pulls the `pointops2`, `megasam`, and `cotracker`
submodules that get compiled below.)

### Checkpoints

| Model | File / location | Source |
|-------|-----------------|--------|
| SAM2 | `$SAM2_DIR/checkpoints/sam2_hiera_large.pt` (override with `SAM2_CHECKPOINT`) | `third_party/sam2/checkpoints/download_ckpts.sh` |
| Gripper detector | `$GRIPPER_DETECTOR_DIR/ckpt/model_final.pth` | [Google Drive](https://drive.google.com/file/d/1qQV-yPZHqW9Z_eKR_U0aTnkcKpQ1em9V/view) (`gdown 1qQV-yPZHqW9Z_eKR_U0aTnkcKpQ1em9V -O model_final.pth`) |
| TAPIP3D | `$TAPIP3D_DIR/checkpoints/tapip3d_final.pth` | https://huggingface.co/zbww/tapip3d/resolve/main/tapip3d_final.pth |
| MolmoPoint | downloaded automatically by `transformers` | HF `allenai/MolmoPoint-8B` (override with `MOLMOPOINT_MODEL`) |
| SAM-Audio | downloaded automatically | HF `facebook/sam-audio-large` (override with `SAM_AUDIO_MODEL`) |

TAPIP3D also pulls MoGe / UniDepth / cotracker3 weights automatically at runtime (needs
network access on the first run).

### Environment install

`base`:

```bash
conda create -n base python=3.10
conda activate base
pip install numpy opencv-python av scipy scikit-learn matplotlib pillow imageio \
            pupil-apriltags requests
```

`sam2`:

```bash
conda create -n sam2 python=3.10
conda activate sam2
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e third_party/sam2          # installs the SAM-2 package + hydra/iopath deps
```

`molmopoint`:

```bash
conda create -n molmopoint python=3.10
conda activate molmopoint
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate einops   # model auto-downloads on first run
```

`gripper_det` (detectron2 compiled from source):

```bash
conda create -n gripper_det python=3.10
conda activate gripper_det
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
conda install -c nvidia cuda-toolkit=12.8
pip install opencv-python
export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="12.0"
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

`tapip3d` (compiles `pointops2` + `megasam`):

```bash
conda create -n tapip3d python=3.10
conda activate tapip3d
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 "xformers==0.0.30" \
            --index-url https://download.pytorch.org/whl/cu128
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
pip install -r "$TAPIP3D_DIR/requirements.txt"
conda install -c nvidia cuda-toolkit=12.8

export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="12.0"
export LIBRARY_PATH=$CONDA_PREFIX/lib:$LIBRARY_PATH

cd "$TAPIP3D_DIR/third_party/pointops2"     && python setup.py install && cd -
cd "$TAPIP3D_DIR/third_party/megasam/base"  && python setup.py install && cd -
```

> **megasam + torch 2.7 patch:** megasam (and its bundled `lietorch`) call the removed
> `Tensor.type()` API in their `AT_DISPATCH_*` macros, which fails to compile against
> torch 2.7. Replace `.type()` with `.scalar_type()` in the dispatch calls under
> `$TAPIP3D_DIR/third_party/megasam/base/` (the `.cu`/`.cpp` files in `src/`,
> `thirdparty/lietorch/`, and `extras/`) before building. `.device().type()` calls are
> fine and must be left alone.

`sam-audio` (optional, only for step 11 — not needed with `--skip-sam-audio`):

```bash
conda create -n sam-audio python=3.10
conda activate sam-audio
pip install torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cu128
pip install sam-audio                     # provides the `sam_audio` module (model auto-downloads)
```

## Usage

### 1. Start servers

```bash
bash start_servers.sh
```

This starts MolmoPoint (:8765) and SAM2 (:8767). Wait for both servers to print "ready"
before running the pipeline. `Ctrl+C` cleanly terminates all children.

> **Env path:** `start_servers.sh` finds the env interpreters automatically from the active
> conda install (`$CONDA_PREFIX`), so just activate conda first (`conda activate base`). It
> also honours `$ENVS_ROOT` / `$CONDA_ENVS_DIRS` overrides and falls back to `/home/envs`.
> If it can't locate them it exits with `missing env python`; in that case point it at the
> right directory explicitly:
> ```bash
> ENVS_ROOT=$HOME/miniconda3/envs bash start_servers.sh
> ```

SAM-Audio (:8766) is **not** started by this script. If you want the SAM-Audio separation
step, start it manually in a separate terminal first (see below); otherwise run the
pipeline with `--skip-sam-audio`, or it will abort at step 11.

### SAM-Audio (step 11, optional)

SAM-Audio separation (step 11) requires the SAM-Audio server running on `:8766`. Start it
manually before running the pipeline:

```bash
conda run -n sam-audio python sam_audio_server.py
```

Don't need the separated audio? Pass `--skip-sam-audio` — step 11 is skipped entirely (no
server, no `sam-audio` env needed), loudness (step 12) is computed on the original video's
audio track instead of the separated target, and the final PKL is still produced. Without
the flag, the pipeline fails at step 11 if `:8766` is not reachable.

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
| `--skip-sam-audio` | off | Skip SAM-Audio separation (step 11, no `:8766` server needed); loudness (step 12) is computed on the original video audio track and the final PKL is still produced |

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
