"""MolmoPoint worker (runs in the `molmopoint` env). ~33GB of weights.

Hosted by favg.host:
    point(image_path, prompt) -> {"points": [[conf, ?, x, y], ...], "generated_text": str}

Override the model with MOLMOPOINT_MODEL (default allenai/MolmoPoint-8B).
"""

import os
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor

transformers.logging.set_verbosity_info()

CHECKPOINT = os.environ.get("MOLMOPOINT_MODEL", "allenai/MolmoPoint-8B")


def load():
    t0 = time.time()
    print(f"loading model weights from {CHECKPOINT} (8 shards, ~33GB) ...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        CHECKPOINT, trust_remote_code=True, dtype="auto", device_map="cuda",
        local_files_only=True,
    )
    processor = AutoProcessor.from_pretrained(
        CHECKPOINT, trust_remote_code=True, padding_side="left",
        local_files_only=True,
    )
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)
    return {"model": model, "processor": processor}


def point(state, image_path, prompt):
    model, processor = state["model"], state["processor"]
    messages = [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image", "image": str(image_path)},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True, padding=True,
        return_pointing_metadata=True,
    )
    metadata = inputs.pop("metadata")
    inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(
            **inputs,
            logits_processor=model.build_logit_processor_from_inputs(inputs),
            max_new_tokens=200,
        )

    generated_tokens = output[:, inputs["input_ids"].size(1):]
    generated_text = processor.post_process_image_text_to_text(
        generated_tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False,
    )[0]
    points = model.extract_image_points(
        generated_text,
        metadata["token_pooling"],
        metadata["subpatch_mapping"],
        metadata["image_sizes"],
    )
    return {"points": np.array(points).tolist(), "generated_text": generated_text}


HANDLERS = {"point": point}
