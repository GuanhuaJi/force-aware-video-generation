"""SAM-Audio separation worker (runs in the `sam-audio` env).

Hosted by favg.host:
    separate(video_path, description, target_path, residual_path, mask_path="")
        -> {"target_path": ..., "residual_path": ..., "sample_rate": 48000}

Output paths are explicit (no more deriving names from the video stem).
Override the model with SAM_AUDIO_MODEL (default facebook/sam-audio-large).
"""

import os
import time
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torchcodec.decoders import VideoDecoder
from sam_audio import SAMAudio, SAMAudioProcessor

CHECKPOINT = os.environ.get("SAM_AUDIO_MODEL", "facebook/sam-audio-large")


def load():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"loading model from {CHECKPOINT} ...", flush=True)
    model = SAMAudio.from_pretrained(CHECKPOINT).to(device).eval()
    processor = SAMAudioProcessor.from_pretrained(CHECKPOINT)
    print(f"loaded in {time.time() - t0:.1f}s, device: {device}", flush=True)
    return {"model": model, "processor": processor, "device": device}


def separate(state, video_path, description, target_path, residual_path, mask_path=""):
    model, processor, device = state["model"], state["processor"], state["device"]
    print(f"request: video={video_path}, mask={mask_path or '(none)'}, "
          f"desc='{description}'", flush=True)
    t0 = time.time()

    decoder = VideoDecoder(str(video_path))
    frames = decoder[:]

    if mask_path:
        # Visual prompting: load the mask and apply it
        mask_path = str(mask_path)
        if mask_path.endswith(".npz"):
            mask = torch.from_numpy(np.load(mask_path)["mask"])
        else:
            mask = torch.from_numpy(np.load(mask_path))
        masked_videos = processor.mask_videos([frames], [mask])
        inputs = processor(
            audios=[str(video_path)],
            descriptions=[description or ""],
            masked_videos=masked_videos,
        ).to(device)
    else:
        # Text-only prompting
        inputs = processor(
            audios=[str(video_path)],
            descriptions=[description or ""],
        ).to(device)

    with torch.inference_mode():
        result = model.separate(inputs)

    sample_rate = processor.audio_sampling_rate
    Path(target_path).parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(target_path), result.target[0].cpu().unsqueeze(0), sample_rate)
    torchaudio.save(str(residual_path), result.residual[0].cpu().unsqueeze(0), sample_rate)
    print(f"saved: {target_path}, {residual_path} (total {time.time() - t0:.1f}s)",
          flush=True)

    return {
        "target_path": str(target_path),
        "residual_path": str(residual_path),
        "sample_rate": sample_rate,
    }


HANDLERS = {"separate": separate}
