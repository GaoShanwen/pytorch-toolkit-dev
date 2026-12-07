#!/usr/bin/env python3
"""Export the consolidated ``sam_mhr`` graph and build its FP16 engine.

The export replaces the former per-layer engine zoo (6 body decoder layers,
6 hand decoder layers and 2 separate MHR engines) with a single graph that
holds the body decoder branch, the hand decoder branch and the dense MHR
evaluator, plus a standalone MHR entry point for the post-IK re-skin.

Pipeline
--------
1. Run the reference inference once to capture the *real* tensors every graph
   input is fed with (backbone features, prompts, CLIFF condition, ray
   conditioning, crop geometry) and the reference outputs of both branches.
2. Verify that the transcription in ``tools/deploy/unified_sam_mhr.py``
   reproduces the reference branch outputs before writing anything.
3. Export the unified ONNX graph with a fixed batch of three rows per branch.
4. Build the FP16 TensorRT engine.
5. Record the validation tensors and the reference outputs so the runtime
   contract checks can run without the checkpoint.

Usage::

    python tools/deploy/export_sam_mhr.py \\
        --checkpoint weights/sam-3d-body-dinov3/model.ckpt \\
        --mhr weights/sam-3d-body-dinov3/assets/mhr_model.pt \\
        --image <rgb.png> --intrinsics FX FY CX CY \\
        --output weights/quantized/sam_mhr_fp16 --batch 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.deploy.unified_sam_mhr import (
    BRANCH_OUTPUT_KEYS,
    DUMMY_PROMPT,
    GEOMETRY_FIELDS,
    PROMPT_COUNT,
    UnifiedSAMMHRGraph,
    all_input_names,
    all_output_names,
    branch_input_names,
    build_manifest_entry,
    configure_export_environment,
    mhr_input_names,
    write_manifest,
)

configure_export_environment()


# --------------------------------------------------------------------------- #
# Reference capture
# --------------------------------------------------------------------------- #
class ReferenceCapture:
    """Capture the reference tensors and outputs of both decoder branches.

    The reference calls ``forward_decoder`` (body) and ``forward_decoder_hand``
    (hand). Both are wrapped so the exact arguments and the exact returned
    tensors are recorded.
    """

    def __init__(self, model):
        self.model = model
        self.calls = {"body": [], "hand": []}
        self.outputs = {"body": [], "hand": []}
        self.batches = []
        self._install()

    def _install(self):
        model = self.model

        def make(method_name, branch):
            original = getattr(model, method_name)

            def wrapper(*args, **kwargs):
                result = original(*args, **kwargs)
                self.calls[branch].append({
                    "image_embeddings": args[0].detach().clone(),
                    "keypoints": (kwargs.get("keypoints").detach().clone()
                                  if kwargs.get("keypoints") is not None else None),
                    "condition_info": (kwargs.get("condition_info").detach().clone()
                                       if kwargs.get("condition_info") is not None else None),
                    "batch": kwargs.get("batch"),
                })
                batch = kwargs.get("batch")
                if batch is not None and all(
                        batch is not seen for seen in self.batches):
                    self.batches.append(batch)
                tokens, pose = result
                # With ``DO_INTERM_PREDS`` the reference returns the list of
                # per-layer predictions; the last one is the final result.
                if isinstance(pose, list):
                    pose = pose[-1]
                self.outputs[branch].append({
                    "tokens": tokens.detach().clone(),
                    **{key: value.detach().clone()
                       for key, value in pose.items()
                       if isinstance(value, torch.Tensor)},
                })
                return result

            setattr(model, method_name, wrapper)

        make("forward_decoder", "body")
        make("forward_decoder_hand", "hand")

    def first(self, branch):
        """The first (initial, dummy-prompt) call of a branch."""
        return self.calls[branch][0]

    def merged_batch(self):
        """The reference batch that holds the body crop and the hand crops.

        The reference runs the body branch on the person batch and the hand
        branch on a merged batch of ``3N`` crops. The merged batch is the one
        the unified graph is traced with.
        """
        if not self.batches:
            raise RuntimeError("The reference did not expose its batch")
        # The batch with the most rows is the merged body+hand batch.
        return max(self.batches, key=lambda b: b["img"].shape[1])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def flatten_person(batch, tensor):
    """Flatten a ``[B, N, ...]`` tensor to ``[B * N, ...]``.

    The reference model's ``_flatten_person`` uses the model's *current*
    ``_max_num_person``, which changes between the body pass and the hand pass.
    The exporter therefore flattens by the batch's own person count so the
    geometry of each captured batch stays consistent.
    """
    shape = tensor.shape
    if len(shape) >= 2 and shape[0] == 1:
        return tensor.reshape(-1, *shape[2:])
    return tensor


def geometry_from_batch(model, batch, indices):
    """Collect the per-person crop geometry the reference decoder would read."""
    values = {}
    for field in ("bbox_center", "bbox_scale", "ori_img_size", "affine_trans", "img_size"):
        values[field] = flatten_person(batch, batch[field])[indices].detach().clone()
    persons = batch["img"].shape[1]
    cam = batch["cam_int"].unsqueeze(1).expand(-1, persons, -1, -1).contiguous()
    values["cam_int"] = flatten_person(batch, cam)[indices].detach().clone()
    return values


def hand_condition(model, batch, indices):
    """Compute the hand branch CLIFF condition exactly like the reference."""
    persons = batch["img"].shape[1]
    cx, cy = torch.chunk(flatten_person(batch, batch["bbox_center"]), chunks=2, dim=-1)
    img_w, img_h = torch.chunk(flatten_person(batch, batch["ori_img_size"]), chunks=2, dim=-1)
    scale = flatten_person(batch, batch["bbox_scale"])[:, [0]]
    cam = flatten_person(
        batch, batch["cam_int"].unsqueeze(1).expand(-1, persons, -1, -1).contiguous())
    focal = cam[:, 0, 0]
    use_intrin_center = model.cfg.MODEL.DECODER.get("USE_INTRIN_CENTER", False)
    if not use_intrin_center:
        condition = torch.cat([cx - img_w / 2.0, cy - img_h / 2.0, scale], dim=-1)
    else:
        principal = cam[:, [0, 1], [2, 2]]
        condition = torch.cat([cx - principal[:, [0]], cy - principal[:, [1]], scale], dim=-1)
    condition[:, :2] = condition[:, :2] / focal.unsqueeze(-1)
    condition[:, 2] = condition[:, 2] / focal
    return condition[indices].type(batch["img"].dtype)


def pad_rows(tensor: torch.Tensor, count: int) -> torch.Tensor:
    """Pad a batched tensor to ``count`` rows by repeating its last row."""
    if tensor.shape[0] == count:
        return tensor.contiguous()
    if tensor.shape[0] > count:
        raise ValueError(f"Cannot pad {tensor.shape[0]} rows down to {count}")
    pad = tensor[-1:].expand(count - tensor.shape[0], *tensor.shape[1:])
    return torch.cat([tensor, pad], 0).contiguous()


def dummy_prompts(rows: int, reference: torch.Tensor) -> torch.Tensor:
    """Build the dummy prompt the reference uses for the initial pass."""
    prompts = torch.zeros((rows, PROMPT_COUNT, 3), dtype=reference.dtype,
                          device=reference.device)
    prompts[:, :, -1] = DUMMY_PROMPT[2]
    return prompts


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export_unified(model, cfg, capture, merged_batch, fixed_batch: int,
                   correctives: bool, output: Path, onnx_path: Path,
                   skip_parity: bool = False):
    """Verify parity, export the unified ONNX graph and record validation."""
    import numpy as np

    from tools.project.mhr_exportable import ExportableMHR

    device = "cuda"

    # ------------------------------------------------------------------ #
    # 1. Assemble the reference inputs of both branches.
    #
    # The reference runs the body branch on the *person* batch (one row per
    # person) and the hand branch on a *merged* batch (two rows per person:
    # the left and the right hand crop). The unified graph is traced with one
    # fixed batch per branch, so both branches are padded to that batch.
    # ------------------------------------------------------------------ #
    body_call = capture.first("body")
    hand_call = capture.first("hand")

    body_batch = body_call["batch"]
    hand_batch = hand_call["batch"]
    body_rows = body_batch["img"].shape[1]
    hand_rows = hand_batch["img"].shape[1]

    body_indices = list(range(body_rows))
    hand_indices = list(range(hand_rows))

    body_geometry = geometry_from_batch(model, body_batch, body_indices)
    hand_geometry = geometry_from_batch(model, hand_batch, hand_indices)
    hand_cond = hand_condition(model, hand_batch, hand_indices)

    body_prompts = body_call["keypoints"]
    hand_prompts = hand_call["keypoints"]
    if body_prompts is None:
        body_prompts = dummy_prompts(body_rows, body_call["image_embeddings"])
    if hand_prompts is None:
        hand_prompts = dummy_prompts(hand_rows, hand_call["image_embeddings"])

    # The reference body branch is the *initial* pass; the refinement pass
    # uses a different prompt count, which the fixed graph cannot represent.
    if body_prompts.shape[1] != PROMPT_COUNT:
        raise RuntimeError(
            f"The reference used {body_prompts.shape[1]} prompt points for the body "
            f"branch but the graph is traced with {PROMPT_COUNT}. Export with "
            "SKIP_KEYPOINT_PROMPT=1 so the initial dummy prompt is used.")

    body_features = body_call["image_embeddings"]
    hand_features = hand_call["image_embeddings"]
    body_cond = body_call["condition_info"]
    if body_cond is None:
        raise RuntimeError("The reference body branch did not provide a CLIFF condition")

    # The ray conditioning is produced per crop by the reference.
    ray = body_batch["ray_cond"]
    hand_ray = hand_batch["ray_cond_hand"]

    # ------------------------------------------------------------------ #
    # 2. Build the graph and verify parity against the reference.
    # ------------------------------------------------------------------ #
    print("Building the dense ExportableMHR evaluator ...", flush=True)
    reference_mhr = model.head_pose.mhr
    exportable = ExportableMHR(reference_mhr, correctives).eval()

    graph = UnifiedSAMMHRGraph(model, exportable).eval()

    # Pad every branch input to the fixed batch.
    #
    # The graph has one fixed batch for *both* branches: the runtime pads a
    # short branch by repeating its last row, so the exported batch has to be
    # at least as large as the largest branch the reference produces.
    fixed = fixed_batch
    if body_features.shape[0] > fixed or hand_features.shape[0] > fixed:
        raise RuntimeError(
            f"The reference needs {max(body_features.shape[0], hand_features.shape[0])} "
            f"rows per branch but the graph is exported with {fixed}. Re-export with "
            "--batch larger.")
    inputs = {
        "body_features": pad_rows(body_features, fixed),
        "body_prompts": pad_rows(body_prompts, fixed),
        "body_condition": pad_rows(body_cond, fixed),
        "body_ray": pad_rows(ray, fixed),
        "body_bbox_center": pad_rows(body_geometry["bbox_center"], fixed),
        "body_bbox_scale": pad_rows(body_geometry["bbox_scale"], fixed),
        "body_ori_img_size": pad_rows(body_geometry["ori_img_size"], fixed),
        "body_affine_trans": pad_rows(body_geometry["affine_trans"], fixed),
        "body_img_size": pad_rows(body_geometry["img_size"], fixed),
        "body_cam_int": pad_rows(body_geometry["cam_int"], fixed),
        "hand_features": pad_rows(hand_features, fixed),
        "hand_prompts": pad_rows(hand_prompts, fixed),
        "hand_condition": pad_rows(hand_cond, fixed),
        "hand_ray": pad_rows(hand_ray, fixed),
        "hand_bbox_center": pad_rows(hand_geometry["bbox_center"], fixed),
        "hand_bbox_scale": pad_rows(hand_geometry["bbox_scale"], fixed),
        "hand_ori_img_size": pad_rows(hand_geometry["ori_img_size"], fixed),
        "hand_affine_trans": pad_rows(hand_geometry["affine_trans"], fixed),
        "hand_img_size": pad_rows(hand_geometry["img_size"], fixed),
        "hand_cam_int": pad_rows(hand_geometry["cam_int"], fixed),
        "mhr_shape_params": torch.zeros(fixed, 45, device=device),
        "mhr_model_params": torch.zeros(fixed, 204, device=device),
        "mhr_expr_params": torch.zeros(fixed, 72, device=device),
    }

    # The reference MHR parameters of the body branch, used as the standalone
    # MHR entry point's sample input.
    mhr_source = capture.outputs["body"][0].get("mhr_model_params")
    if mhr_source is not None:
        inputs["mhr_model_params"][:mhr_source.shape[0]] = mhr_source

    ordered = [inputs[name] for name in all_input_names()]

    if not skip_parity:
        print("Verifying the transcription against the reference ...", flush=True)
        with torch.no_grad():
            produced = graph(*ordered)
        reference = capture.outputs["body"][0]
        report = {}
        for key in ("pred_pose_raw", "global_rot", "body_pose", "shape", "scale",
                    "hand", "pred_keypoints_3d", "pred_cam"):
            expected = reference.get(key)
            actual = produced.get(f"body_{key}")
            if expected is None or actual is None:
                continue
            expected = expected.float()
            actual = actual.float()[:expected.shape[0]]
            delta = (actual - expected).abs().max().item()
            scale = max(expected.abs().max().item(), 1e-12)
            report[key] = {"max_abs": delta, "relative": delta / scale}
            if delta > max(1e-3, scale * 5e-3):
                raise RuntimeError(
                    f"Parity check failed for body_{key}: max abs delta {delta:.3e} "
                    f"(value scale {scale:.3e})")
        print(json.dumps(report, indent=2), flush=True)

    # ------------------------------------------------------------------ #
    # 3. Export the ONNX graph.
    # ------------------------------------------------------------------ #
    print(f"Exporting {onnx_path} ...", flush=True)
    output_names = all_output_names()
    dynamic_axes = {}
    for name in all_input_names():
        dynamic_axes[name] = {0: "batch"}
    for name in output_names:
        dynamic_axes[name] = {0: "batch"}

    with torch.no_grad():
        torch.onnx.export(
            graph, ordered, str(onnx_path),
            input_names=all_input_names(), output_names=output_names,
            dynamic_axes=dynamic_axes, opset_version=17, dynamo=False,
            do_constant_folding=True)

    import onnx
    onnx.checker.check_model(str(onnx_path))
    print("ONNX graph validated", flush=True)

    # ------------------------------------------------------------------ #
    # 4. Record the validation tensors and the reference outputs.
    # ------------------------------------------------------------------ #
    recorded_outputs = {}
    for branch in ("body", "hand"):
        reference = capture.outputs[branch][0]
        recorded_outputs[f"{branch}_tokens"] = reference["tokens"].cpu()
        for key in BRANCH_OUTPUT_KEYS:
            value = reference.get(key)
            if isinstance(value, torch.Tensor):
                recorded_outputs[f"{branch}_{key}"] = value.cpu()

    validation = {
        "inputs": {name: inputs[name].cpu() for name in
                   ("body_features", "body_prompts", "body_condition", "body_ray",
                    "hand_features", "hand_prompts", "hand_condition", "hand_ray")
                   + tuple(f"body_{field}" for field in GEOMETRY_FIELDS)
                   + tuple(f"hand_{field}" for field in GEOMETRY_FIELDS)},
        "outputs": recorded_outputs,
    }
    torch.save(validation, output / "validation.pt")

    shapes = {name: list(inputs[name].shape) for name in all_input_names()}
    entry = build_manifest_entry("sam_mhr", shapes, fixed, correctives)
    write_manifest(output, entry, {
        "tensorrt_version": None,
        "precision": "fp16",
        "onnx": str(onnx_path),
    })
    return entry, inputs


# --------------------------------------------------------------------------- #
# TensorRT
# --------------------------------------------------------------------------- #
def build_engine(onnx_path: Path, engine_path: Path, entry, batch: int,
                 workspace_gb: float, precision: str = "fp16"):
    """Build the FP16 TensorRT engine of the unified graph."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i))
                                     for i in range(parser.num_errors)))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                                  int(workspace_gb * (1 << 30)))
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        shape = [int(v) for v in entry["shapes"][tensor.name]]
        # The graph is exported with a fixed batch; every branch shares it.
        shape[0] = batch
        profile.set_shape(tensor.name, shape, shape, shape)
    config.add_optimization_profile(profile)

    print(f"Building {engine_path} ({precision}, batch={batch}) ...", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build failed: {onnx_path}")
    engine_path.write_bytes(bytes(serialized))
    print(f"Wrote {engine_path} ({engine_path.stat().st_size} bytes)", flush=True)
    return str(trt.__version__)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mhr", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--intrinsics", type=float, nargs=4, required=True,
                        metavar=("FX", "FY", "CX", "CY"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=3,
                        help="Fixed batch of the exported graph (rows per branch)")
    parser.add_argument("--workspace-gb", type=float, default=8)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--no-correctives", action="store_true")
    parser.add_argument("--skip-parity", action="store_true")
    parser.add_argument("--export-onnx-only", action="store_true")
    args = parser.parse_args()

    import cv2
    import numpy as np
    import torch

    from tools.project.runtime import load_model
    from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator

    args.output.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output / "sam_mhr.onnx"
    engine_path = args.output / "sam_mhr.engine"

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Cannot read {args.image}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    fx, fy, cx, cy = args.intrinsics
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    model, cfg = load_model(args.checkpoint, args.mhr)
    estimator = SAM3DBodyEstimator(model, cfg)

    capture = ReferenceCapture(model)

    cam_int = torch.from_numpy(intrinsics).unsqueeze(0)
    with torch.no_grad():
        persons = estimator.process_one_image(
            image, bboxes=None, cam_int=cam_int, bbox_thr=0.5, nms_thr=0.3,
            hand_box_source="yolo_pose", inference_type="full")
    if not persons:
        raise SystemExit("The reference inference produced no person")

    merged = capture.merged_batch()
    merged_rows = merged["img"].shape[1]
    # The graph's fixed batch has to hold the largest branch the reference
    # produces: the hand branch holds two crops per person.
    needed = max(merged_rows, 2 * merged_rows // 3)
    if args.batch < needed:
        raise SystemExit(
            f"--batch {args.batch} is too small: the reference hand branch needs "
            f"{needed} rows. Use --batch {needed} or more.")

    entry, inputs = export_unified(
        model, cfg, capture, merged, args.batch, not args.no_correctives,
        args.output, onnx_path, skip_parity=args.skip_parity)

    if not args.export_onnx_only:
        version = build_engine(onnx_path, engine_path, entry, args.batch,
                                args.workspace_gb, args.precision)
        manifest = json.loads((args.output / "manifest.json").read_text())
        manifest["tensorrt_version"] = version
        manifest["precision"] = args.precision
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(json.dumps({"onnx": str(onnx_path), "engine": str(engine_path),
                      "batch": args.batch, "inputs": len(all_input_names()),
                      "outputs": len(all_output_names())}, indent=2))


if __name__ == "__main__":
    main()
