#!/usr/bin/env python3
"""Analyze per-frame LUFS loudness of a video's audio track.

Extracts audio, computes short-term LUFS for each video frame's time window,
and plots a loudness curve.

Usage:
    python analyze_loudness.py --video video.mp4 --output loudness.npz --plot loudness.png
"""

import argparse
from pathlib import Path

import av
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compute_lufs_per_frame(audio, sr, fps, gate_threshold=-70):
    """Compute short-term LUFS for each video frame's time window.

    Uses pyloudnorm for ITU-R BS.1770 measurement.
    Each frame gets a ~0.4s window centered on it (or shorter at edges).
    """
    import pyloudnorm as pyln

    meter = pyln.Meter(sr, block_size=0.4)
    n_samples = len(audio)
    duration = n_samples / sr
    n_frames = int(duration * fps)

    window_samples = int(0.4 * sr)  # 0.4s window
    half_window = window_samples // 2

    lufs_values = []
    for f in range(n_frames):
        center = int(f / fps * sr)
        start = max(0, center - half_window)
        end = min(n_samples, center + half_window)
        chunk = audio[start:end]

        # pyloudnorm needs at least 0.4s, pad if needed
        if len(chunk) < window_samples:
            chunk = np.pad(chunk, (0, window_samples - len(chunk)))

        try:
            lufs = meter.integrated_loudness(chunk.reshape(-1, 1))
        except Exception:
            lufs = -70.0

        if np.isinf(lufs) or np.isnan(lufs):
            lufs = -70.0
        lufs_values.append(lufs)

    return np.array(lufs_values)


def run(video, output, plot, fps=30.0, subsample_factor=1):

    # Extract audio using PyAV
    print(f"extracting audio from {video} ...")
    container = av.open(video)
    audio_stream = container.streams.audio[0]
    sr = audio_stream.rate

    frames = []
    for frame in container.decode(audio=0):
        arr = frame.to_ndarray()
        if arr.ndim > 1:
            arr = arr.mean(axis=0)  # stereo -> mono
        frames.append(arr)
    container.close()
    audio = np.concatenate(frames).astype(np.float64)
    # Normalize if int format
    if audio.max() > 1.0:
        audio = audio / 32768.0
    print(f"audio: {len(audio)} samples, sr={sr}, {len(audio)/sr:.2f}s")

    # Compute LUFS per frame
    print("computing LUFS per frame ...")
    lufs = compute_lufs_per_frame(audio, sr, fps)

    # Linearize: -70 LUFS = 1.0, every +10 LUFS doubles the value
    # linear = 2^((lufs - (-70)) / 10) = 2^((lufs + 70) / 10)
    linear = np.power(2.0, (lufs + 70.0) / 10.0)

    # Save both
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, lufs=lufs, linear=linear, fps=fps,
             subsample_factor=subsample_factor)
    print(f"saved -> {output_path}")

    time_axis = np.arange(len(lufs)) / fps

    # Plot: two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    # Top: LUFS
    ax1.plot(time_axis, lufs, color="steelblue", linewidth=1)
    ax1.fill_between(time_axis, lufs, -70, alpha=0.3, color="steelblue")
    ax1.set_ylabel("LUFS")
    ax1.set_title("Per-Frame Loudness (LUFS)")
    ax1.set_ylim(bottom=min(lufs.min() - 5, -70), top=max(lufs.max() + 5, -10))
    ax1.grid(True, alpha=0.3)

    # Bottom: Linearized
    ax2.plot(time_axis, linear, color="darkorange", linewidth=1)
    ax2.fill_between(time_axis, linear, 0, alpha=0.3, color="darkorange")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Linear loudness")
    ax2.set_title("Per-Frame Loudness (linearized, -70 LUFS = 1, +10 LUFS = 2x)")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    plot_path = Path(plot)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"saved plot -> {plot_path}")

    # Summary
    print(f"\n--- Loudness Summary ---")
    print(f"  frames: {len(lufs)}")
    print(f"  LUFS range: [{lufs.min():.1f}, {lufs.max():.1f}]")
    print(f"  linear range: [{linear.min():.2f}, {linear.max():.2f}]")
    if (lufs > -70).any():
        print(f"  mean LUFS (non-silent): {lufs[lufs > -70].mean():.1f}")
        print(f"  mean linear (non-silent): {linear[lufs > -70].mean():.2f}")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--output", required=True, help="output .npz")
    ap.add_argument("--plot", required=True, help="output .png")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--subsample-factor", type=int, default=1, help="analyze every Nth frame")
    args = ap.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()

"""
How to run:

    pip install pyloudnorm  (if not installed)

    python /workspace/force-aware-video-generation/analyze_loudness.py \
        --video /path/to/video.mp4 \
        --output /path/to/audio/loudness.npz \
        --plot /path/to/overlays/loudness.png
"""
