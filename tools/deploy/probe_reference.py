#!/usr/bin/env python3
"""Probe the reference model and capture the unified-graph inputs.

Runs the reference ``SAM3DBodyEstimator`` inference once and records exactly
the tensors the consolidated ``sam_mhr`` graph consumes:

* the DINOv3 features of the body crops and of the hand crops,
* the prompt keypoints of both branches,
* the CLIFF condition of both branches,
* the ray conditioning of both branches,
* the raw MHR parameter tensors used by the standalone MHR entry point.

The captured tensors are written to an ``.npz`` so the export and the
validation can run without re-executing the reference model, and they double
as the parity target for the exported graph.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.deploy.unified_sam_mhr import configure_export_environment

configure_export_environment()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mhr", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--intrinsics", type=float, nargs=4, required=True,
                        metavar=("FX", "FY", "CX", "CY"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import cv2
    import numpy as np
    import torch

    from tools.project.runtime import load_model
    from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Cannot read {args.image}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    fx, fy, cx, cy = args.intrinsics
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    model, cfg = load_model(args.checkpoint, args.mhr)
    estimator = SAM3DBodyEstimator(model, cfg)

    captured: dict = {}

    # ------------------------------------------------------------------ #
    # Capture the graph inputs at the exact call sites of the reference.
    # ------------------------------------------------------------------ #
    current_branch = {"name": None}
    call_counter = {"body": 0, "hand": 0}
    prompt_calls = {"body": [], "hand": []}

    def decoder_hook(name):
        """Track which branch is currently running."""
        def fn(mod, args__, kwargs__):
            current_branch["name"] = name
            return None
        return fn

    handles = []
    for name, module in (("body", model.decoder), ("hand", model.decoder_hand)):
        handles.append(module.register_forward_pre_hook(decoder_hook(name), with_kwargs=True))

    # The prompt encoder is called *before* the decoder, so the active branch
    # is tracked by wrapping the two reference entry points directly.
    def wrap_branch_entry(name):
        method_name = "forward_decoder" if name == "body" else "forward_decoder_hand"
        original = getattr(model, method_name)

        def wrapper(*args, **kwargs):
            current_branch["name"] = name
            call_counter[name] += 1
            return original(*args, **kwargs)

        setattr(model, method_name, wrapper)

    wrap_branch_entry("body")
    wrap_branch_entry("hand")

    # The ray-conditioning modules receive the raw (B, C, H, W) embeddings and
    # the (B, 2, H, W) ray conditioning: exactly the two tensors the exported
    # graph takes for each branch.
    ray_state = {"body": None, "hand": None}

    def make_ray_hook(branch):
        def fn(mod, args__, kwargs__):
            embeddings, ray = args__[0], args__[1]
            ray_state[branch] = (embeddings.detach().clone(), ray.detach().clone())
            return None
        return fn

    handles.append(model.ray_cond_emb.register_forward_pre_hook(make_ray_hook("body"),
                                                                 with_kwargs=True))
    handles.append(model.ray_cond_emb_hand.register_forward_pre_hook(make_ray_hook("hand"),
                                                                      with_kwargs=True))

    # The prompt encoder receives the keypoints of both branches. Which branch
    # is active is determined by the decoder that is currently running, so the
    # branch is tracked through the decoder hook below.
    prompt_state = {"body": None, "hand": None}
    current_branch = {"name": None}

    def prompt_hook(mod, args__, kwargs__):
        keypoints = kwargs__.get("keypoints")
        if keypoints is None and args__:
            keypoints = args__[0]
        if keypoints is None or current_branch["name"] is None:
            return None
        branch = current_branch["name"]
        prompt_calls[branch].append(keypoints.detach().clone())
        return None

    handles.append(model.prompt_encoder.register_forward_pre_hook(prompt_hook, with_kwargs=True))

    # The MHR asset is a TorchScript module, which does not support hooks.
    # It is wrapped in a transparent recorder module instead, exactly like the
    # per-component export does.
    class MHRRecorder(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, *args):
            if "shape" not in mhr_state:
                mhr_state["shape"] = args[0].detach().clone()
                mhr_state["model_params"] = args[1].detach().clone()
                mhr_state["expr"] = args[2].detach().clone()
            return self.module(*args)

    mhr_state: dict = {}
    model.head_pose.mhr = MHRRecorder(model.head_pose.mhr)
    model.head_pose_hand.mhr = MHRRecorder(model.head_pose_hand.mhr)

    cam_int = torch.from_numpy(intrinsics).unsqueeze(0)
    with torch.no_grad():
        persons = estimator.process_one_image(
            image, bboxes=None, cam_int=cam_int,
            bbox_thr=0.5, nms_thr=0.3, hand_box_source="yolo_pose",
            inference_type="full")

    for handle in handles:
        handle.remove()

    # ------------------------------------------------------------------ #
    # Assemble the captured graph inputs.
    # ------------------------------------------------------------------ #
    body_embeddings, body_ray = ray_state["body"]
    hand_embeddings, hand_ray = ray_state["hand"]

    payload = {
        "body_embeddings": body_embeddings.cpu().numpy(),
        "hand_embeddings": hand_embeddings.cpu().numpy(),
        "body_ray_cond": body_ray.cpu().numpy(),
        "hand_ray_cond": hand_ray.cpu().numpy(),
        "body_keypoints": prompt_calls["body"][0].cpu().numpy(),
        "hand_keypoints": prompt_calls["hand"][0].cpu().numpy(),
        "mhr_shape_params": mhr_state["shape"].cpu().numpy(),
        "mhr_model_params": mhr_state["model_params"].cpu().numpy(),
        "mhr_expr_params": mhr_state["expr"].cpu().numpy(),
    }

    # The reference runs the body decoder twice: once with the dummy prompt
    # and once with the wrist/elbow keypoint prompt during the IK stage. The
    # second call is the refinement pass and is captured separately.
    if len(prompt_calls["body"]) > 1:
        payload["body_keypoints_refine"] = prompt_calls["body"][1].cpu().numpy()
    if len(prompt_calls["hand"]) > 1:
        payload["hand_keypoints_refine"] = prompt_calls["hand"][1].cpu().numpy()

    # The CLIFF condition is recomputed from the batch, so capture it directly
    # from the model's own helper to stay bit-exact with the reference.
    batch = estimator.batch
    if batch is not None:
        condition = model._get_decoder_condition(batch)
        if condition is not None:
            payload["body_condition"] = condition.cpu().numpy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **payload)
    summary = {"tensors": {key: list(value.shape) for key, value in payload.items()},
               "calls": call_counter,
               "persons": len(persons)}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
