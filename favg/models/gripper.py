"""Gripper detector worker (detectron2, runs in the `gripper_det` env).

Hosted by favg.host:
    detect(image_path, conf_thresh) -> {"boxes": [[x1,y1,x2,y2], ...], "scores": [...]}

The Gripper_detector repo location comes from $GRIPPER_DETECTOR_DIR.
"""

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


def load():
    cfg = get_cfg()
    cfg.merge_from_file(str(GRIPPER_DETECTOR_DIR / "config" / "det_config.yaml"))
    cfg.MODEL.WEIGHTS = str(GRIPPER_DETECTOR_DIR / "ckpt" / "model_final.pth")
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_model(cfg)
    model.eval()
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)

    aug = T.ResizeShortestEdge(
        [cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MIN_SIZE_TEST], cfg.INPUT.MAX_SIZE_TEST
    )
    return {"cfg": cfg, "model": model, "aug": aug}


def detect(state, image_path, conf_thresh=0.9):
    cfg, model, aug = state["cfg"], state["model"], state["aug"]

    image_cv2 = cv2.imread(str(image_path))
    original_image = image_cv2[:, :, ::-1] if cfg.INPUT.FORMAT == "RGB" else image_cv2
    height, width = original_image.shape[:2]
    image = aug.get_transform(original_image).apply_image(original_image)
    image_tensor = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))

    with torch.no_grad():
        predictions = model([{"image": image_tensor, "height": height, "width": width}])

    instances = predictions[0]["instances"]
    keep = instances.scores >= conf_thresh
    return {
        "boxes": instances.pred_boxes.tensor[keep].cpu().numpy().tolist(),
        "scores": instances.scores[keep].cpu().numpy().tolist(),
    }


HANDLERS = {"detect": detect}
