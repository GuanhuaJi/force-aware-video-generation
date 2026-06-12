#!/usr/bin/env python3
"""Detect grippers in an image using detectron2. Outputs JSON to stdout.

    python detect_gripper.py <image_path> [--conf-thresh 0.9]
"""

import argparse
import json
import os
import sys
from pathlib import Path

GRIPPER_DETECTOR_DIR = Path(
    os.environ.get("GRIPPER_DETECTOR_DIR", "/workspace/Gripper_detector")
).expanduser()
sys.path.insert(0, str(GRIPPER_DETECTOR_DIR))

import cv2
import torch
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
import detectron2.data.transforms as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image_path")
    ap.add_argument("--conf-thresh", type=float, default=0.9)
    args = ap.parse_args()

    cfg = get_cfg()
    gripper_dir = GRIPPER_DETECTOR_DIR
    cfg.merge_from_file(str(gripper_dir / "config" / "det_config.yaml"))
    cfg.MODEL.WEIGHTS = str(gripper_dir / "ckpt" / "model_final.pth")
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.conf_thresh
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(cfg)
    model.eval()
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)

    aug = T.ResizeShortestEdge(
        [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST], cfg.INPUT.MAX_SIZE_TEST
    )

    image_cv2 = cv2.imread(args.image_path)
    original_image = image_cv2[:, :, ::-1] if cfg.INPUT.FORMAT == "RGB" else image_cv2
    height, width = original_image.shape[:2]
    image = aug.get_transform(original_image).apply_image(original_image)
    image_tensor = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))

    with torch.no_grad():
        predictions = model([{"image": image_tensor, "height": height, "width": width}])

    instances = predictions[0]["instances"]
    boxes = instances.pred_boxes.tensor.cpu().numpy().tolist()
    scores = instances.scores.cpu().numpy().tolist()

    print(json.dumps({"boxes": boxes, "scores": scores}))


if __name__ == "__main__":
    main()

"""
How to run:

    conda activate gripper_det
    python /workspace/force-aware-video-generation/detect_gripper.py /path/to/image.png

Outputs JSON to stdout: {"boxes": [[x1,y1,x2,y2], ...], "scores": [0.98, ...]}
"""
