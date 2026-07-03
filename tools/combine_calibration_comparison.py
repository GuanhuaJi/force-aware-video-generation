#!/usr/bin/env python3
"""Combine trajectory views from two calibration methods side by side.

Creates compare_top.png, compare_front.png, compare_side.png — each showing
Method A (global) on the left and Method B (basebox) on the right.
"""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def combine_pair(img_a_path, img_b_path, label_a, label_b, output_path):
    """Place two images side by side with labels on top."""
    img_a = Image.open(img_a_path)
    img_b = Image.open(img_b_path)

    # Resize to same height if needed
    if img_a.height != img_b.height:
        target_h = max(img_a.height, img_b.height)
        if img_a.height != target_h:
            ratio = target_h / img_a.height
            img_a = img_a.resize((int(img_a.width * ratio), target_h), Image.LANCZOS)
        if img_b.height != target_h:
            ratio = target_h / img_b.height
            img_b = img_b.resize((int(img_b.width * ratio), target_h), Image.LANCZOS)

    label_h = 50
    gap = 20
    total_w = img_a.width + gap + img_b.width
    total_h = label_h + img_a.height

    canvas = Image.new("RGB", (total_w, total_h), "white")

    # Draw labels
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except (OSError, IOError):
        font = ImageFont.load_default()

    # Label A (centered above left image)
    bbox_a = draw.textbbox((0, 0), label_a, font=font)
    text_w_a = bbox_a[2] - bbox_a[0]
    draw.text(((img_a.width - text_w_a) // 2, 10), label_a, fill="black", font=font)

    # Label B (centered above right image)
    bbox_b = draw.textbbox((0, 0), label_b, font=font)
    text_w_b = bbox_b[2] - bbox_b[0]
    x_b_start = img_a.width + gap
    draw.text((x_b_start + (img_b.width - text_w_b) // 2, 10), label_b, fill="black", font=font)

    # Paste images
    canvas.paste(img_a, (0, label_h))
    canvas.paste(img_b, (x_b_start, label_h))

    canvas.save(output_path, dpi=(150, 150))
    print(f"Saved -> {output_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir-a", required=True, help="overlays dir for method A (global)")
    ap.add_argument("--dir-b", required=True, help="overlays dir for method B (basebox)")
    ap.add_argument("--output-dir", required=True, help="output directory for comparison images")
    args = ap.parse_args()

    dir_a = Path(args.dir_a)
    dir_b = Path(args.dir_b)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    views = ["top", "front", "side"]
    for view in views:
        fname = f"gripper_base_{view}.png"
        path_a = dir_a / fname
        path_b = dir_b / fname

        if not path_a.exists():
            print(f"WARNING: missing {path_a}")
            continue
        if not path_b.exists():
            print(f"WARNING: missing {path_b}")
            continue

        combine_pair(
            path_a, path_b,
            label_a="Global (calibrate_depth)",
            label_b="Basebox (calibrate_depth_basebox)",
            output_path=out_dir / f"compare_{view}.png",
        )

    print(f"\nAll comparison images saved to {out_dir}/")


if __name__ == "__main__":
    main()
