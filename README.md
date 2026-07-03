# Force-Aware Video Generation

Pipeline for analyzing manipulation videos: extracts gripper trajectory, contact
forces, and audio loudness from RGB-D video, all in the robot base frame.

One command runs everything:

```bash
python pipeline.py wiping_20/1_1 --object-a "white towel" --object-b "wooden table"
```

There are no servers to start and no VRAM to babysit. Model workers spawn on
demand in their own conda envs, GPU-heavy models never coexist, and steps whose
outputs already exist are skipped — re-running only redoes what's missing.

## Architecture

Two collaboration modes, nothing else:

1. **In-process function calls** — steps that live in the base env
   (`favg/native/`: depth calibration, AprilTag pose, trajectory extraction,
   contact detection, base transform, loudness, PKL assembly). No subprocesses,
   no argument re-serialization; plain importable `run()` functions (each still
   has a CLI shim for standalone debugging).

2. **Model workers** — the five models that need their own conda env
   (`favg/models/`: MolmoPoint, SAM2, gripper detector, TAPIP3D, SAM-Audio).
   Each is a module with `load()` + `HANDLERS`, hosted by the generic
   `favg/host.py` inside its env and driven over a stdio JSON-lines protocol.
   `favg/pool.py` owns all lifecycles: spawn on first use, reuse across calls
   and captures, auto-kill at exit, and **GPU exclusivity** — the heavy models
   (MolmoPoint 33GB, TAPIP3D, SAM-Audio) evict each other automatically.

All data between steps flows through files in the capture folder
(`favg/layout.py` is the single source of truth for every path). The steps form
an artifact DAG (`favg/steps.py`): a step runs only when its outputs are
missing, so resume is automatic — delete an artifact, or pass `--from STEP` /
`--force`, to recompute.

### Pipeline steps

| # | Step | Runs as | Description |
|---|------|---------|-------------|
| 1 | `truncate` | native | Drop frame 0 of video.mp4 (+ matching audio slice) |
| 2 | `extract_frame` | native | Extract first frame |
| 3 | `molmopoint` | worker `molmopoint` | Locate object A and B in the first frame |
| 4 | `overlay` | native | Draw detected points on the first frame |
| 5 | `sam2` | worker `sam2` | SAM2 video segmentation for A and B (point prompt) |
| 6 | `gripper` | workers `gripper` + `sam2` | Detect gripper box + SAM2 segmentation (box prompt) |
| 7 | `tapip3d` | worker `tapip3d` | 3D point tracking within masked regions |
| 8 | `calibrate` | native | Align TAPIP3D depth with the depth sensor (optional `--vertical-tilt`) |
| 9 | `gripper_pose` | native | AprilTag camera-to-base calibration + gripper 6DoF trajectory |
| 10 | `contact` | native | Per-frame contact between A and B (normals + centers) |
| 11 | `base_transform` | native | Transform trajectory + contact normals to robot base frame |
| 12 | `sam_audio` | worker `sam_audio` | Target-audio separation (skip with `--skip-sam-audio`) |
| 13 | `loudness` | native | Per-frame LUFS loudness (on separated target, or original audio when skipped) |
| 14 | `assemble_pkl` | native | Final `pipeline_outputs.pkl` (trajectory + forces + loudness) |

### Batch mode

```bash
python pipeline.py wiping_20/* --object-a "white towel" --object-b "wooden table" --skip-sam-audio
```

Batches run **stage-major**: each step over all captures before the next step,
so every model is loaded exactly once per batch (not once per capture).

## Setup

### Conda environments

Env names are fixed in `favg/pool.py`; create them with exactly these names.
The pipeline finds them via the active conda install (`$CONDA_PREFIX`), or
`$ENVS_ROOT` / `$CONDA_ENVS_DIRS` overrides.

| Environment | Hosts | Notes |
|-------------|-------|-------|
| `base` | `pipeline.py` + all native steps | the env you launch from |
| `molmopoint` | MolmoPoint worker | |
| `sam2` | SAM2 worker | |
| `gripper_det` | gripper detector worker | |
| `tapip3d` | TAPIP3D worker | |
| `sam-audio` | SAM-Audio worker | optional — only without `--skip-sam-audio` |

### GPU / CUDA note (Blackwell, RTX PRO 6000 etc.)

The third-party repos pin older stacks (e.g. `torch==2.4.1`/cu124, Python 3.8)
that **do not run on Blackwell (sm_120)**. This setup was built for Blackwell
with: Python 3.10, `torch 2.7.0+cu128`, a per-env CUDA 12.8 toolkit
(`conda install -c nvidia cuda-toolkit=12.8` — the system nvcc is too old for
sm_120), and `TORCH_CUDA_ARCH_LIST=12.0` when compiling extensions. On older
GPUs, follow each repo's original pinned instructions instead.

### Third-party repositories

Not vendored — clone them anywhere and point the env vars at them (this guide
uses `third_party/`, which is gitignored):

```bash
cd third_party
git clone https://github.com/facebookresearch/sam2.git           sam2
git clone https://github.com/Dantong88/Gripper_detector          gripper_detector
git clone --recursive https://github.com/zbw001/TAPIP3D          tapip3d
cd ..

export GRIPPER_DETECTOR_DIR="$PWD/third_party/gripper_detector"
export TAPIP3D_DIR="$PWD/third_party/tapip3d"
# SAM2 is located from the installed `sam2` package automatically;
# override with SAM2_DIR / SAM2_CHECKPOINT / SAM2_MODEL_CFG if needed.
```

(`--recursive` matters for TAPIP3D: it pulls the `pointops2`, `megasam`, and
`cotracker` submodules that get compiled below.)

### Checkpoints

| Model | File / location | Source |
|-------|-----------------|--------|
| SAM2 | `$SAM2_DIR/checkpoints/sam2_hiera_large.pt` | `third_party/sam2/checkpoints/download_ckpts.sh` |
| Gripper detector | `$GRIPPER_DETECTOR_DIR/ckpt/model_final.pth` | [Google Drive](https://drive.google.com/file/d/1qQV-yPZHqW9Z_eKR_U0aTnkcKpQ1em9V/view) (`gdown 1qQV-yPZHqW9Z_eKR_U0aTnkcKpQ1em9V -O model_final.pth`) |
| TAPIP3D | `$TAPIP3D_DIR/checkpoints/tapip3d_final.pth` | https://huggingface.co/zbww/tapip3d/resolve/main/tapip3d_final.pth |
| Depth-Anything V1 (megasam) | `$TAPIP3D_DIR/third_party/megasam/Depth-Anything/checkpoints/depth_anything_vitl14.pth` | https://huggingface.co/spaces/LiheYoung/Depth-Anything/resolve/main/checkpoints/depth_anything_vitl14.pth |
| RAFT (megasam) | `$TAPIP3D_DIR/third_party/megasam/cvd_opt/raft-things.pth` | `raft-things.pth` from the official [RAFT models.zip](https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip) |
| MolmoPoint | auto-downloaded by `transformers` | HF `allenai/MolmoPoint-8B` (override: `MOLMOPOINT_MODEL`) |
| SAM-Audio | auto-downloaded | HF `facebook/sam-audio-large` (override: `SAM_AUDIO_MODEL`) |

The Depth-Anything V1 and RAFT checkpoints are required even in RGB-D mode —
megasam's `inference.py` always runs its full stack (DAV1 + UniDepth + camera
tracking + RAFT flow + CVD). TAPIP3D additionally pulls MoGe / UniDepth /
cotracker3 weights at runtime on first use (needs network access).

### Environment install

`base`:

```bash
conda create -n base python=3.10 && conda activate base
pip install numpy opencv-python av scipy scikit-learn matplotlib pillow \
            imageio pupil-apriltags pyloudnorm
```

`molmopoint`:

```bash
conda create -n molmopoint python=3.10 && conda activate molmopoint
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate einops
```

`sam2`:

```bash
conda create -n sam2 python=3.10 && conda activate sam2
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e third_party/sam2
```

`gripper_det` (detectron2 compiled from source):

```bash
conda create -n gripper_det python=3.10 && conda activate gripper_det
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
conda install -c nvidia cuda-toolkit=12.8
pip install opencv-python
export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="12.0"
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

`tapip3d` (compiles `pointops2` + `megasam`):

```bash
conda create -n tapip3d python=3.10 && conda activate tapip3d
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

> **megasam patches (apply before building):**
> 1. *torch 2.7:* megasam (and its bundled `lietorch`) call the removed
>    `Tensor.type()` API in their `AT_DISPATCH_*` macros. Replace `.type()`
>    with `.scalar_type()` in the dispatch calls under
>    `$TAPIP3D_DIR/third_party/megasam/base/` (the `.cu`/`.cpp` files in
>    `src/`, `thirdparty/lietorch/`, and `extras/`). `.device().type()` calls
>    are fine and must be left alone.
> 2. *Blackwell:* `megasam/base/setup.py` hardcodes `-gencode` flags only up
>    to `sm_90` (it ignores `TORCH_CUDA_ARCH_LIST`) — add
>    `'-gencode=arch=compute_120,code=sm_120',` after each `sm_90` line, or
>    the DROID kernels die with "no kernel image is available".
> 3. *xformers ≥ 0.0.26:* megasam's vendored UniDepth imports
>    `NystromAttention` from the removed `xformers.components.attention`.
>    Wrap the import in
>    `$TAPIP3D_DIR/third_party/megasam/UniDepth/unidepth/layers/nystrom_attention.py`
>    in `try/except ImportError` with an exact-SDPA fallback (same
>    `(b, n, h, d)` call convention).

`sam-audio` (optional):

```bash
conda create -n sam-audio python=3.10 && conda activate sam-audio
pip install torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cu128
pip install sam-audio
```

## Usage

```bash
python pipeline.py <capture...> --object-a "..." --object-b "..." [options]
```

The capture folder must contain `video.mp4`, `depth.npy`, `april_tag_image.png`.

If AprilTag detection fails on your calibration image, drop a hand-made
`T_robot_camera.json` (`{"T_robot_camera": [[...4x4...]]}`) into the capture
folder — the `gripper_pose` step uses it instead of running detection.

| Flag | Default | Description |
|------|---------|-------------|
| `--from STEP` | — | force STEP and everything after it to re-run |
| `--force` | off | re-run every step even if outputs exist |
| `--skip-sam-audio` | off | skip SAM-Audio (no `sam-audio` env needed); loudness uses the original audio track |
| `--subsample-factor` | 6 | TAPIP3D: keep every Nth frame |
| `--grid-spacing` | 8 | TAPIP3D: query point density within masks |
| `--vertical-tilt` | off | calibrate: remove the top-far/bottom-near tilt in monocular depth |
| `--sam-audio-description` | `"the sound of {a} and {b}"` | SAM-Audio text prompt |
| `--sam-audio-mask` | `union` | mask guiding SAM-Audio: `none`/`object_a`/`object_b`/`gripper`/`union` |

Debugging a single model without the pipeline:

```bash
python tools/call_worker.py gripper detect '{"image_path": "/abs/frame.png"}'
python tools/call_worker.py molmopoint point \
    '{"image_path": "/abs/frame.png", "prompt": "point to the towel"}'
```

Debugging a single native step: every `favg/native/*.py` still runs standalone,
e.g. `python favg/native/calibrate_depth.py --result ... --depth-gt ...`.

## Outputs

All outputs live in the capture folder:

```
capture/
  pipeline_result.json          # All paths + timings
  pipeline_outputs.pkl          # Final PKL (trajectory + forces + loudness)
  points.json                   # MolmoPoint detections (step 3 artifact)
  gripper_boxes.json            # Gripper detections (step 6 artifact)
  T_robot_camera.json           # Camera-to-base transform from AprilTag
  video_truncated.mp4           # Input with frame 0 dropped
  overlays/
    first_frame.png  points.png  gripper.png
    object_a_mask.mp4  object_a_overlay.mp4  (same for b / gripper)
    depth_calibration.png  gripper_trajectory.png  gripper_pose.mp4
    gripper_base_{3d,top,front,side}.png  contact.mp4  loudness.png
  masks/
    object_a.npz  object_b.npz  gripper.npz     # bool [N,1,H,W]
    sam_audio_union.npz                          # only with --sam-audio-mask=union
  tracking/
    result.npz  calibrated_result.npz
    gripper_trajectory.npz  gripper_trajectory_base.npz  contact.npz
  audio/
    video_target.wav  video_residual.wav        # SAM-Audio separation
    loudness.npz
```

### PKL format (`pipeline_outputs.pkl`)

```python
{
    "fps": 24.1,                  # Video frame rate
    "frame_step": 6,              # Subsample factor
    "num_frames": 25,             # Number of tracking frames
    "frames": [
        {
            "frame_index": 0,
            "time_sec": 0.0,
            "pose_matrix_4x4_base_rel_to_frame0": np.array((4,4)),
            "raw_forces_before_gating": [        # empty list if no contact
                {
                    "center_xyz_base": np.array((3,)),
                    "direction_xyz_base": np.array((3,)),
                    "num_pairs": 60,
                    "mean_pair_distance_m": 0.003,
                    "importance_score": 12000.0,   # num_pairs * 200
                }
            ],
            "original_audio_lufs": -48.3,
            "original_audio_linear_loudness": 4.5,
        },
        ...
    ]
}
```

## File structure

```
force-aware-video-generation/
  pipeline.py            # CLI entry point — the only thing you run
  favg/
    config.py            # repo paths, env resolution, tunable constants
    layout.py            # CaptureLayout: every capture-folder path
    media.py             # video/image helpers (truncate, overlays, fps)
    host.py              # generic worker host (runs inside foreign envs)
    pool.py              # worker lifecycle + GPU exclusivity
    steps.py             # the artifact DAG + driver
    models/              # model workers: molmopoint, sam2, gripper, tapip3d, sam_audio
    native/              # base-env steps: calibrate_depth, apriltag_pose,
                         #   extract_gripper_trajectory, detect_contact,
                         #   transform_to_base, analyze_loudness
  tools/
    call_worker.py       # poke any model worker directly
    ...                  # one-off analysis/debug scripts
  third_party/           # (gitignored) cloned external repos
```
