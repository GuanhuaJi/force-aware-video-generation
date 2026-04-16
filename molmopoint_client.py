#!/usr/bin/env python3
"""MolmoPoint inference client.

Sends (image_path, prompt) to the running molmopoint_server, receives points,
draws them onto the image, and saves an overlay PNG next to the input.

    python molmopoint_client.py <image_path> "<prompt>"
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SERVER_URL = "http://127.0.0.1:8765/infer"


def draw_overlay(image_path, points, output_path):
    image = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = image.size
    r = max(8, min(w, h) // 40)
    lw = max(2, r // 4)

    idx = 0
    for x, y in np.asarray(points, dtype=float).reshape(-1, 2):
        if np.isnan(x) or np.isnan(y):
            continue
        idx += 1
        draw.ellipse((x - r, y - r, x + r, y + r),
                     fill=(255, 64, 64, 180), outline=(255, 255, 255, 255), width=lw)
        draw.line((x - 2 * r, y, x + 2 * r, y), fill=(255, 255, 255, 255), width=lw)
        draw.line((x, y - 2 * r, x, y + 2 * r), fill=(255, 255, 255, 255), width=lw)
        draw.text((x + r + 4, y - r - 4), str(idx), fill=(255, 255, 255, 255))

    Image.alpha_composite(image, overlay).convert("RGB").save(output_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_path")
    ap.add_argument("prompt")
    ap.add_argument("--output", help="overlay output path")
    args = ap.parse_args()

    image_path = str(Path(args.image_path).resolve())
    payload = json.dumps({"image_path": image_path, "prompt": args.prompt}).encode()
    req = urllib.request.Request(
        SERVER_URL, data=payload, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())

    if "error" in result:
        raise RuntimeError(f"server error: {result['error']}")

    points = result["points"]
    output = args.output or str(
        Path(image_path).with_name(f"{Path(image_path).stem}_molmopoint.png")
    )
    draw_overlay(image_path, np.array(points), output)

    print(json.dumps({
        "image": image_path,
        "prompt": args.prompt,
        "overlay_image": output,
        "generated_text": result["generated_text"],
        "points": points,
    }, indent=2))


if __name__ == "__main__":
    main()

"""
How to run (make sure molmopoint_server.py is running first):

    python /workspace/force-aware-video-generation/molmopoint_client.py \
        /path/to/image.png "point to the red button"

Options:
    --output /path/to/out.png   (default: <image_stem>_molmopoint.png)

Client only needs Pillow + numpy, no torch/transformers.
"""
