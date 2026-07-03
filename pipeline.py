#!/usr/bin/env python3
"""Force-aware video generation pipeline.

One command runs everything: model workers (MolmoPoint, SAM2, gripper
detector, TAPIP3D, SAM-Audio) are spawned on demand in their own conda envs,
talk over a uniform stdio-JSON protocol, and are torn down automatically —
no servers to start, no VRAM babysitting.

Steps skip themselves when their outputs already exist, so re-runs only
redo what's missing. Use --from STEP or --force to recompute.

Usage:
    # single capture
    python pipeline.py wiping_20/1_1 --object-a "towel" --object-b "table"

    # batch (stage-major: each model loads once for the whole batch)
    python pipeline.py wiping_20/* --object-a "towel" --object-b "table" \
        --skip-sam-audio

Each capture folder must contain video.mp4, depth.npy, april_tag_image.png.
"""

import argparse

from favg import log
from favg.layout import CaptureLayout
from favg.pool import WorkerPool
from favg.steps import STEP_NAMES, Ctx, run_pipeline


def parse_args():
    ap = argparse.ArgumentParser(description="Force-aware video generation pipeline")
    ap.add_argument("captures", nargs="+",
                    help="capture folder(s) with video.mp4, depth.npy, april_tag_image.png")
    ap.add_argument("--object-a", required=True, help="description of object A")
    ap.add_argument("--object-b", required=True, help="description of object B")
    ap.add_argument("--from", dest="force_from", choices=STEP_NAMES, default=None,
                    help="force this step and everything after it to re-run "
                         "(earlier steps still skip if their outputs exist)")
    ap.add_argument("--force", action="store_true",
                    help="re-run every step even if outputs exist")
    ap.add_argument("--subsample-factor", type=int, default=6,
                    help="TAPIP3D: keep every Nth frame")
    ap.add_argument("--grid-spacing", type=int, default=8,
                    help="TAPIP3D: sample every Nth pixel in mask")
    ap.add_argument("--sam-audio-description",
                    help="text prompt for SAM-Audio (default: 'the sound of "
                         "{object_a} and {object_b}')")
    ap.add_argument("--sam-audio-mask",
                    choices=["none", "object_a", "object_b", "gripper", "union"],
                    default="union",
                    help="which SAM2 mask to use for visual prompting in sam-audio. "
                         "'union' = object_a ∪ object_b ∪ gripper (default).")
    ap.add_argument("--skip-sam-audio", action="store_true",
                    help="skip SAM-Audio separation; loudness is computed on the "
                         "original video audio track instead, and the final PKL "
                         "is still produced.")
    ap.add_argument("--vertical-tilt", action="store_true",
                    help="calibrate: fit a v-linear offset so top-biased-far / "
                         "bottom-biased-near tilt in monocular depth is removed.")
    return ap.parse_args()


def main():
    args = parse_args()
    pool = WorkerPool()
    ctxs = []
    for cap in args.captures:
        layout = CaptureLayout(cap)
        if not layout.raw_video.exists():
            raise FileNotFoundError(f"{layout.root}: no video.mp4 — not a capture folder?")
        layout.mkdirs()
        ctxs.append(Ctx(args=args, layout=layout, pool=pool))

    log(f"{len(ctxs)} capture(s): {', '.join(c.layout.root.name for c in ctxs)}")
    try:
        run_pipeline(ctxs, force_from=args.force_from, force_all=args.force)
    finally:
        pool.stop_all()


if __name__ == "__main__":
    main()
