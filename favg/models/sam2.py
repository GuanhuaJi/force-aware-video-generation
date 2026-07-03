"""SAM2 video segmentation worker (runs in the `sam2` env).

Hosted by favg.host:
    segment(video_path, output_path, points=None, labels=None, box=None, frame_idx=0)
        -> {"mask_path": ..., "num_frames": N, "height": H, "width": W}

Saves the mask as .npz (bool [N, 1, H, W]) plus <stem>_mask.mp4 and
<stem>_overlay.mp4 into the capture's overlays/ dir for eyeballing.

The SAM2 install is located from the imported `sam2` package; override with
SAM2_DIR / SAM2_CHECKPOINT / SAM2_MODEL_CFG / SAM2_CONFIG_DIR.
"""

import os
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

from hydra.core.global_hydra import GlobalHydra
from hydra import initialize_config_dir
import sam2 as sam2_pkg
from sam2.build_sam import build_sam2_video_predictor

SAM2_PACKAGE_DIR = Path(sam2_pkg.__file__).resolve().parent
SAM2_DIR = Path(os.environ.get("SAM2_DIR", SAM2_PACKAGE_DIR.parent)).expanduser()

CHECKPOINT = os.environ.get(
    "SAM2_CHECKPOINT", str(SAM2_DIR / "checkpoints" / "sam2_hiera_large.pt")
)
MODEL_CFG = os.environ.get("SAM2_MODEL_CFG", "sam2/sam2_hiera_l.yaml")
SAM2_CONFIG_DIR = os.environ.get("SAM2_CONFIG_DIR", str(SAM2_PACKAGE_DIR / "configs"))


def load():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"loading checkpoint: {CHECKPOINT}", flush=True)
    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=SAM2_CONFIG_DIR, version_base="1.2")
    predictor = build_sam2_video_predictor(MODEL_CFG, CHECKPOINT, device=device)
    print(f"model loaded in {time.time() - t0:.1f}s, device: {device}", flush=True)
    return predictor


def segment(predictor, video_path, output_path, points=None, labels=None,
            box=None, frame_idx=0):
    print(f"request: video={video_path}, points={points}, box={box}, frame={frame_idx}",
          flush=True)
    t0 = time.time()
    inference_state = predictor.init_state(video_path=str(video_path))
    print(f"video loaded in {time.time() - t0:.1f}s", flush=True)

    kwargs = dict(
        inference_state=inference_state,
        frame_idx=frame_idx,
        obj_id=1,
        normalize_coords=True,
    )
    if points:
        kwargs["points"] = np.array(points, dtype=np.float32)
        kwargs["labels"] = np.array(labels or [1] * len(points), dtype=np.int32)
    if box:
        kwargs["box"] = np.array(box, dtype=np.float32)

    predictor.add_new_points_or_box(**kwargs)

    t1 = time.time()
    masks = {}
    for fid, obj_ids, video_res_masks in predictor.propagate_in_video(inference_state):
        masks[fid] = (video_res_masks[0] > 0.0).cpu().numpy()  # [1, H, W] bool
    print(f"propagation done in {time.time() - t1:.1f}s, {len(masks)} frames", flush=True)

    num_frames = max(masks.keys()) + 1
    mask_array = np.stack([masks[i] for i in range(num_frames)], axis=0)  # [N,1,H,W]

    np.savez_compressed(output_path, mask=mask_array)
    print(f"saved mask -> {output_path} "
          f"({os.path.getsize(output_path) / 1e6:.1f}MB)", flush=True)

    _save_visualizations(video_path, output_path, mask_array, num_frames)
    predictor.reset_state(inference_state)

    return {
        "mask_path": str(output_path),
        "num_frames": int(mask_array.shape[0]),
        "height": int(mask_array.shape[2]),
        "width": int(mask_array.shape[3]),
    }


def _save_visualizations(video_path, output_path, mask_array, num_frames):
    """Write <stem>_mask.mp4 + <stem>_overlay.mp4 into the sibling overlays/ dir."""
    overlay_dir = Path(output_path).parent.parent / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(output_path).stem  # e.g. "object_a"

    mask_vis = (mask_array[:, 0] * 255).astype(np.uint8)  # [N, H, W]
    mask_rgb = np.stack([mask_vis, mask_vis, mask_vis], axis=-1)
    iio.imwrite(str(overlay_dir / f"{stem}_mask.mp4"), mask_rgb,
                fps=30, codec="libx264", plugin="pyav")

    frames = iio.imread(str(video_path), plugin="pyav")  # [N, H, W, 3] uint8
    color = np.array([255, 64, 64], dtype=np.uint8)  # red tint
    alpha = 0.4
    overlay_frames = []
    for i in range(min(len(frames), num_frames)):
        frame = frames[i].copy()
        m = mask_array[i, 0]
        frame[m] = (frame[m] * (1 - alpha) + color * alpha).astype(np.uint8)
        overlay_frames.append(frame)
    iio.imwrite(str(overlay_dir / f"{stem}_overlay.mp4"), np.stack(overlay_frames),
                fps=30, codec="libx264", plugin="pyav")


HANDLERS = {"segment": segment}
