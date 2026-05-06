#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def load_grayscale_depth(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Failed to read depth image: {path}")

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 2:
        gray = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] >= 3:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported depth image shape: {image.shape}")

    return gray.astype(np.float32)


def convert_gray_to_depth_meters(gray: np.ndarray, max_depth_m: float) -> np.ndarray:
    gray_01 = np.clip(gray / 255.0, 0.0, 1.0)
    return (1.0 - gray_01) * max_depth_m


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a grayscale depth PNG to metric depth with black=max depth and white=0m."
    )
    parser.add_argument("--input-png", required=True, help="Input depth PNG path")
    parser.add_argument("--output-npy", required=True, help="Output float32 depth .npy path")
    parser.add_argument(
        "--max-depth-m",
        type=float,
        default=3.0,
        help="Depth value mapped from pure black. Default: 3.0 meters",
    )
    args = parser.parse_args()

    gray = load_grayscale_depth(args.input_png)
    depth_m = convert_gray_to_depth_meters(gray, max_depth_m=args.max_depth_m).astype(np.float32)

    output_path = Path(args.output_npy).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, depth_m)

    print(f"input_png: {Path(args.input_png).expanduser().resolve()}")
    print(f"output_npy: {output_path}")
    print(f"max_depth_m: {args.max_depth_m:.6f}")
    print(f"shape: {tuple(depth_m.shape)}")
    print(f"depth_min_m: {float(depth_m.min()):.6f}")
    print(f"depth_max_m: {float(depth_m.max()):.6f}")


if __name__ == "__main__":
    main()
