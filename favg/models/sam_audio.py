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
# "bfloat16" halves VRAM (~29GB -> ~17GB) at a small quality cost — useful
# when the GPU is shared with a training job.
DTYPE = os.environ.get("SAM_AUDIO_DTYPE", "")


def load():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"loading model from {CHECKPOINT} (dtype={DTYPE or 'float32'}) ...",
          flush=True)
    model = SAMAudio.from_pretrained(CHECKPOINT)
    dtype = None
    if DTYPE == "bfloat16":
        dtype = torch.bfloat16
        model = model.to(dtype)
    model = model.to(device).eval()
    processor = SAMAudioProcessor.from_pretrained(CHECKPOINT)
    print(f"loaded in {time.time() - t0:.1f}s, device: {device}", flush=True)
    return {"model": model, "processor": processor, "device": device,
            "dtype": dtype}


def separate(state, video_path, description, target_path, residual_path,
             mask_path="", anchors=None, predict_spans=False,
             reranking_candidates=1):
    """anchors: [["+", start_sec, end_sec], ...] span prompts ("-" = negative).
    predict_spans / reranking_candidates: quality knobs (slower, better)."""
    model, processor, device = state["model"], state["processor"], state["device"]
    print(f"request: video={video_path}, mask={mask_path or '(none)'}, "
          f"desc='{description}', anchors={anchors}, "
          f"spans={predict_spans}, candidates={reranking_candidates}", flush=True)
    t0 = time.time()

    kwargs = {}
    if anchors:
        kwargs["anchors"] = [[tuple(a) for a in anchors]]
    if mask_path:
        # Visual prompting: load the mask and apply it
        mask_path = str(mask_path)
        decoder = VideoDecoder(str(video_path))
        frames = decoder[:]
        if mask_path.endswith(".npz"):
            mask = torch.from_numpy(np.load(mask_path)["mask"])
        else:
            mask = torch.from_numpy(np.load(mask_path))
        kwargs["masked_videos"] = processor.mask_videos([frames], [mask])

    inputs = processor(
        audios=[str(video_path)],
        descriptions=[description or ""],
        **kwargs,
    ).to(device)
    if state["dtype"] is not None:
        for attr in ("audios", "masked_video"):
            v = getattr(inputs, attr, None)
            if torch.is_tensor(v) and v.is_floating_point():
                setattr(inputs, attr, v.to(state["dtype"]))
            elif isinstance(v, list):
                setattr(inputs, attr, [
                    t.to(state["dtype"])
                    if torch.is_tensor(t) and t.is_floating_point() else t
                    for t in v])

    import contextlib
    # autocast bridges any remaining fp32 activations (vision transforms,
    # rankers) against bf16 weights when running reduced-precision.
    amp = (torch.autocast("cuda", dtype=state["dtype"])
           if state["dtype"] is not None else contextlib.nullcontext())
    with torch.inference_mode(), amp:
        result = model.separate(inputs, predict_spans=predict_spans,
                                reranking_candidates=reranking_candidates)

    sample_rate = processor.audio_sampling_rate
    Path(target_path).parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(target_path),
                    result.target[0].float().cpu().unsqueeze(0), sample_rate)
    torchaudio.save(str(residual_path),
                    result.residual[0].float().cpu().unsqueeze(0), sample_rate)
    print(f"saved: {target_path}, {residual_path} (total {time.time() - t0:.1f}s)",
          flush=True)

    return {
        "target_path": str(target_path),
        "residual_path": str(residual_path),
        "sample_rate": sample_rate,
    }


HANDLERS = {"separate": separate}
