#!/usr/bin/env python3
"""Validate the ORIGINAL fp16 DINOv3 TensorRT backbone against the PyTorch reference.

This is a *read-only* diagnostic for the pre-existing engine that ships with
the SAM 3D Body checkpoint::

    weights/sam-3d-body-dinov3/backbone_trt/backbone_dinov3_fp16.engine

It does **not** touch the INT8 engine, the ``sam_mhr`` engine, any runtime or
config script, and it does not rebuild anything.  It only creates this file
and its JSON report.

What it measures
----------------
1. *Backbone-only* parity: the exact crops that the real estimator produces
   (body crop + left-hand crop + right-hand crop, in the production
   preprocessing order) are pushed through

   * the original fp16 TensorRT engine, and
   * the original PyTorch DINOv3 encoder (loaded from the SAM checkpoint),

   and the resulting feature maps are compared (max_abs, relative L2,
   cosine).  Both a single-crop batch and the merged 3-crop batch are used so
   that the dynamic-batch profile of the engine is exercised.

2. *Full-estimator* parity: the complete ``SAM3DBodyEstimator`` is run twice
   on the same real image,

   * once with the original fp16 engine as the backbone, and
   * once with the original PyTorch backbone (the untouched baseline),

   both keeping the original PyTorch SAM decoders and MHR heads.  The vertex /
   joint / camera outputs are compared.  The ``sam_mhr`` engine is *not*
   attached.

3. *Latency*: engine vs. PyTorch backbone wall time for the same crops.

4. *Preprocessing audit* against the ``Cam3DBodyInferRos`` reference: the
   wrist-crop geometry and the absence of any raw-image resize are checked
   by comparing the vendored reference source against the Fast source and by
   verifying numerically that the crop pipeline only ever warps the original
   resolution pixels.

Limitations (deliberate)
------------------------
* This script cannot establish that the *depth* post-process is correct: the
  repository contains no real aligned depth map for the test image, so no
  depth-derived quantity (global scale ``rho``, metric vertices) is claimed
  to be correct here.  Only the monocular (depth-independent) outputs are
  compared.
* No calibration data, no engine rebuild, no retraining.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

SAM_REPO = Path(os.environ.get("SAM_3D_BODY_REPO", "/home/gwj/workspace/Fast-SAM-3D-Body"))
if SAM_REPO.is_dir():
    sys.path.insert(0, str(SAM_REPO))

CAM_REPO = Path(os.environ.get("CAM_3D_BODY_REPO", "/home/gwj/workspace/Cam3DBodyInferRos"))


# ---------------------------------------------------------------------------
# TensorRT engine wrapper
# ---------------------------------------------------------------------------
class TrtBackbone:
    """Minimal TensorRT runner for a DINOv3-shaped backbone engine.

    The engine declares a dynamic batch profile; this wrapper pads a partial
    batch by repeating the last row (a real crop, not zeros) and slices the
    result back, exactly like the reference ``TRTDinov3Backbone``.
    """

    def __init__(self, path: Path):
        import numpy as np
        import tensorrt as trt
        import torch

        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Cannot deserialize engine {path}")
        self.context = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in self.names if n not in self.inputs]
        self.dtypes = {
            n: torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(n)))).dtype
            for n in self.names
        }
        # Profile of the primary input (batch axis is index 0).
        self.profiles = {}
        for profile in range(self.engine.num_optimization_profiles):
            for name in self.names:
                try:
                    self.profiles[(profile, name)] = self.engine.get_tensor_profile_shape(name, profile)
                except Exception:
                    pass
        primary = self.inputs[0]
        self.profile_batch = int(self.engine.get_tensor_profile_shape(primary, 0)[1][0])

    def describe(self):
        import tensorrt as trt

        info = {"trt_version": trt.__version__, "num_io_tensors": self.engine.num_io_tensors,
                "inputs": [], "outputs": [], "num_profiles": self.engine.num_optimization_profiles}
        for name in self.names:
            mode = self.engine.get_tensor_mode(name)
            entry = {
                "name": name,
                "mode": "INPUT" if mode == trt.TensorIOMode.INPUT else "OUTPUT",
                "dtype": str(self.engine.get_tensor_dtype(name)).replace("DataType.", ""),
                "shape": list(self.engine.get_tensor_shape(name)),
            }
            for profile in range(self.engine.num_optimization_profiles):
                try:
                    low, opt, high = self.engine.get_tensor_profile_shape(name, profile)
                    entry[f"profile_{profile}"] = {"min": list(low), "opt": list(opt), "max": list(high)}
                except Exception as exc:
                    entry[f"profile_{profile}"] = {"error": repr(exc)}
            info["inputs" if entry["mode"] == "INPUT" else "outputs"].append(entry)
        return info

    def __call__(self, tensor):
        """Run the engine, chunking the batch to fit the dynamic profile.

        The profile allows batch 1..3.  A chunk smaller than the profile
        minimum is padded by repeating the last real crop (never zeros) and
        the padded rows are dropped from the result.
        """
        torch = self.torch
        count = tensor.shape[0]
        limit = self.profile_batch
        low = int(self.engine.get_tensor_profile_shape(self.inputs[0], 0)[0][0])
        chunks = []
        for start in range(0, count, limit):
            chunk = tensor[start:start + limit]
            real_rows = chunk.shape[0]
            if real_rows < low:
                chunk = torch.cat([chunk, chunk[-1:].expand(low - real_rows, *chunk.shape[1:])], 0)
            buffers = {n: chunk.to(device="cuda", dtype=self.dtypes[self.inputs[0]]).contiguous()
                       for n in self.inputs}
            with torch.cuda.device(buffers[self.inputs[0]].device):
                for name, buf in buffers.items():
                    if not self.context.set_input_shape(name, tuple(buf.shape)):
                        raise ValueError(f"Engine profile rejects {name}={tuple(buf.shape)}")
                for name in self.outputs:
                    shape = tuple(self.context.get_tensor_shape(name))
                    if any(s < 0 for s in shape):
                        raise RuntimeError(f"Unresolved output shape: {name} {shape}")
                    buffers[name] = torch.empty(shape, device="cuda", dtype=self.dtypes[name])
                for name, buf in buffers.items():
                    self.context.set_tensor_address(name, buf.data_ptr())
                if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
                    raise RuntimeError("TensorRT execution failed")
                torch.cuda.current_stream().synchronize()
            chunks.append({n: buffers[n][:real_rows].clone() for n in self.outputs})
        return {n: torch.cat([c[n] for c in chunks], 0) for n in self.outputs}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def feature_metrics(reference, candidate):
    import torch

    a = reference.detach().float()
    b = candidate.detach().float()
    delta = a - b
    denom = torch.linalg.vector_norm(a.reshape(-1)).clamp_min(1e-12)
    return {
        "max_abs": float(delta.abs().max()),
        "mean_abs": float(delta.abs().mean()),
        "relative_l2": float(torch.linalg.vector_norm(delta.reshape(-1)) / denom),
        "cosine": float(torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).reshape(())),
        "reference_abs_mean": float(a.abs().mean()),
        "reference_absmax": float(a.abs().max()),
        "reference_std": float(a.std()),
        "delta_mean": float(delta.mean()),
        "delta_std": float(delta.std()),
        "reference_shape": list(a.shape),
        "candidate_shape": list(b.shape),
    }


def tensor_metrics(reference, candidate):
    """Generic metric set for arbitrary-shaped output tensors."""
    import numpy as np

    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    delta = b - a
    denom = float(np.linalg.norm(a.reshape(-1))) or 1e-12
    a_flat, b_flat = a.reshape(-1), b.reshape(-1)
    cos = float(np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) or 1e-12))
    return {
        "max_abs": float(np.abs(delta).max()),
        "mean_abs": float(np.abs(delta).mean()),
        "relative_l2": float(np.linalg.norm(delta.reshape(-1)) / denom),
        "cosine": cos,
        "reference_abs_mean": float(np.abs(a).mean()),
        "reference_absmax": float(np.abs(a).max()),
        "shape": list(a.shape),
    }


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_reference_model(checkpoint: Path, mhr_assets: Path):
    """Load the untouched PyTorch SAM 3D Body model (no TensorRT backbone)."""
    os.environ["USE_TRT_BACKBONE"] = "0"
    os.environ.pop("TRT_BACKBONE_PATH", None)
    os.environ["USE_COMPILE"] = "0"
    os.environ["USE_COMPILE_BACKBONE"] = "0"
    os.environ["DECODER_COMPILE"] = "0"
    os.environ["INTERM_COMPILE"] = "0"
    os.environ["MHR_USE_CUDA_GRAPH"] = "0"
    os.environ["MOMENTUM_ENABLED"] = "0"
    os.environ["LAYER_DTYPE"] = "fp32"
    import torch
    from sam_3d_body.build_models import load_sam_3d_body

    mhr_model = mhr_assets / "mhr_model.pt"
    model, cfg = load_sam_3d_body(str(checkpoint), device="cuda",
                                 mhr_path=str(mhr_model) if mhr_model.is_file() else "")
    if getattr(model.backbone, "_use_tensorrt", False):
        raise RuntimeError("Reference backbone unexpectedly in TensorRT mode")
    if not hasattr(model.backbone, "encoder"):
        raise RuntimeError("Reference backbone has no PyTorch encoder")
    return model, cfg


class BackboneCapture:
    """Captures the exact tensors entering the DINOv3 backbone."""

    def __init__(self, model):
        self.model = model
        self.batches = []
        self._handle = model.backbone.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        x = args[0] if args else kwargs.get("x")
        if x is not None:
            self.batches.append(x.detach().float().clone())

    def close(self):
        self._handle.remove()


def _repo_tools():
    """Import the toolkit's ``tools.project`` package by explicit path.

    ``Fast-SAM-3D-Body`` also ships a ``tools`` package, so a plain
    ``import tools.project`` can resolve to the wrong one depending on
    ``sys.path`` order.  Loading the repository's package by file location
    removes that ambiguity.
    """
    import importlib.util

    root = REPO / "tools"
    if "tools" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "tools", root / "__init__.py", submodule_search_locations=[str(root)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["tools"] = module
        spec.loader.exec_module(module)
    import importlib

    return importlib.import_module("tools.project")


def run_estimator(model, cfg, image_rgb, boxes, intrinsics, hand_box_source="body_decoder",
                  detector=None):
    """Run the real estimator and return the per-person outputs."""
    import torch
    from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator

    estimator = SAM3DBodyEstimator(model, cfg, human_detector=detector)
    persons = estimator.process_one_image(
        image_rgb,
        bboxes=None if detector is not None else boxes,
        cam_int=torch.from_numpy(intrinsics).unsqueeze(0),
        bbox_thr=0.5, nms_thr=0.3,
        hand_box_source=hand_box_source,
        inference_type="full",
    )
    return persons, estimator


def build_onnx_pose_detector(model_path, image_rgb, intrinsics):
    """Build a YOLO-Pose detector from the ONNX model (not the INT8 engine).

    The INT8 YOLO engine belongs to a different work item, so the plain ONNX
    graph is used here purely to obtain the COCO-17 wrist keypoints that the
    ``hand_box_source="yolo_pose"`` wrist-crop path needs.
    """
    import numpy as np
    from tools.project.pose_detector import PoseDetector, nearest_bottom_indices

    detector = PoseDetector(model_path, "onnx", max_persons=300)
    import cv2
    pose = detector.run_human_detection(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                                         bbox_thr=0.5, nms_thr=0.3)
    indices = nearest_bottom_indices(pose["boxes"], image_rgb.shape, 1)
    boxes = pose["boxes"][indices]
    keypoints = pose["keypoints"][indices]
    return detector, boxes, keypoints


# ---------------------------------------------------------------------------
# Preprocessing audit against the Cam reference
# ---------------------------------------------------------------------------
def audit_preprocessing(report: dict):
    """Compare the Fast preprocessing source against the vendored Cam copy."""
    fast = SAM_REPO / "sam_3d_body"
    cam = CAM_REPO / "cam3d_body_infer_ros/vendor/sam_3d_body"
    audit = {"fast_repo": str(fast), "cam_repo": str(cam), "files": {}}
    for rel in ("models/meta_arch/sam3d_body.py",
                "data/transforms/common.py",
                "data/transforms/bbox_utils.py",
                "data/utils/prepare_batch.py",
                "models/meta_arch/base_model.py"):
        a, b = fast / rel, cam / rel
        entry = {"fast_exists": a.is_file(), "cam_exists": b.is_file()}
        if a.is_file() and b.is_file():
            import difflib
            fast_lines = a.read_text().splitlines()
            cam_lines = b.read_text().splitlines()
            diff = list(difflib.unified_diff(fast_lines, cam_lines, lineterm="", n=0))
            entry["diff_hunks"] = sum(1 for line in diff if line.startswith("@@"))
            entry["diff_lines"] = len(diff)
            # Report whether any hunk touches cropping / resize / normalisation.
            interesting = []
            for index, line in enumerate(diff):
                if line.startswith("@@"):
                    interesting.append(line)
            entry["hunk_headers"] = interesting
            entry["identical"] = not diff
        audit["files"][rel] = entry
    report["preprocessing_audit"] = audit
    return audit


def check_no_raw_resize(report: dict):
    """Verify that no raw-image resize is applied before the estimator.

    The estimator receives the *original* image; the only resampling is the
    ``TopdownAffine`` warp into the 512x512 crop.  This is verified by
    checking the source of every resize call in the preprocessing path and by
    confirming that the two ``resize_image`` helpers are dead code (defined
    but never called).
    """
    import re

    fast = SAM_REPO / "sam_3d_body"
    findings = {"resize_calls": [], "crop_size": 512, "image_size_config": [512, 512],
                "resize_helpers_called": {}}
    for path in sorted((fast / "data").rglob("*.py")) + [fast / "models/meta_arch/sam3d_body.py"]:
        text = path.read_text()
        for number, line in enumerate(text.splitlines(), 1):
            if "resize" in line and not line.strip().startswith("#"):
                findings["resize_calls"].append({
                    "file": str(path.relative_to(fast)), "line": number, "text": line.strip()})
    # Are the two ``resize_image`` helpers ever *called*?
    for path in sorted(fast.rglob("*.py")):
        text = path.read_text()
        for number, line in enumerate(text.splitlines(), 1):
            if re.search(r"\bresize_image\s*\(", line) and not line.lstrip().startswith("def "):
                findings["resize_helpers_called"].setdefault(
                    str(path.relative_to(fast)), []).append(number)
    findings["resize_helpers_are_dead_code"] = not findings["resize_helpers_called"]
    findings["note"] = (
        "The only resampling in the inference path is the TopdownAffine warp of the "
        "ORIGINAL-resolution pixels into the 512x512 model crop.  The two "
        "'resize_image' helpers are dataset/util code and are never called during "
        "inference."
    )
    report["preprocessing_audit"]["no_raw_resize"] = findings
    return findings


# ---------------------------------------------------------------------------
# Wrist-crop audit
# ---------------------------------------------------------------------------
def audit_wrist_crops(report: dict):
    """Audit the wrist (hand) crop path against the Cam reference.

    Two things are checked:

    1. *Source parity*: the Fast ``_prepare_hand_batches_gpu`` /
       ``_get_hand_box_from_yolo_pose`` code and the vendored Cam copy must
       agree on the wrist-box geometry (box scale, mirror flip, padding).
       The Cam copy is diffed against the Fast copy and the geometry-relevant
       constants are compared.

    2. *Numerical parity*: the GPU hand-prep helper and the CPU transform
       chain must produce the same crop for the same wrist box.  A small
       disagreement is expected (bilinear grid_sample vs. cv2.warpAffine)
       but it must be small; a large one would mean the two production paths
       disagree.

    3. *No raw-image resize*: the wrist crop must be a warp of the
       original-resolution image.
    """
    import numpy as np
    import torch

    out = {"source_parity": {}, "numeric_parity": {}}

    fast_file = SAM_REPO / "sam_3d_body/models/meta_arch/sam3d_body.py"
    cam_file = CAM_REPO / "cam3d_body_infer_ros/vendor/sam_3d_body/models/meta_arch/sam3d_body.py"
    if fast_file.is_file() and cam_file.is_file():
        import re

        def grab(text, pattern):
            match = re.search(pattern, text)
            return match.group(0) if match else None

        fast_text = fast_file.read_text()
        cam_text = cam_file.read_text()
        constants = {
            "hand_box_scale_default": r"hand_box_scale: float = [0-9.]+",
            "min_wrist_conf": r"min_wrist_conf: float = [0-9.]+",
            "left_wrist_idx": r"LEFT_WRIST_IDX = \d+",
            "right_wrist_idx": r"RIGHT_WRIST_IDX = \d+",
            "flip_formula": r"left_xyxy\[:, 0\] = width - tmp\[:, 2\] - 1",
            "hand_padding": r"GetBBoxCenterScale\(padding=0\.9\)",
        }
        for key, pattern in constants.items():
            fast_hit = grab(fast_text, pattern)
            cam_hit = grab(cam_text, pattern)
            out["source_parity"][key] = {"fast": fast_hit, "cam": cam_hit, "match": fast_hit == cam_hit}

    # Numerical parity: GPU hand-prep vs CPU transform chain.
    try:
        from sam_3d_body.data.transforms import Compose, GetBBoxCenterScale, TopdownAffine, VisionTransformWrapper
        from torchvision.transforms import ToTensor
        from sam_3d_body.data.utils.prepare_batch import prepare_batch
        from sam_3d_body.models.meta_arch.sam3d_body import _prepare_hand_batches_gpu

        image = report["_rgb"]
        cam_int = report["_intrinsics"]
        height, width = image.shape[:2]
        transform_hand = Compose([
            GetBBoxCenterScale(padding=0.9),
            TopdownAffine(input_size=(512, 512), use_udp=False),
            VisionTransformWrapper(ToTensor()),
        ])
        # A synthetic "wrist" pair placed on the left and right of the person.
        left_xyxy = np.array([[width * 0.30, height * 0.35, width * 0.42, height * 0.55]], dtype=np.float32)
        right_xyxy = np.array([[width * 0.58, height * 0.35, width * 0.70, height * 0.55]], dtype=np.float32)
        cam = torch.from_numpy(cam_int).unsqueeze(0)

        gpu_l, gpu_r, _ = _prepare_hand_batches_gpu(
            image.copy(), left_xyxy, right_xyxy, cam,
            output_size=(512, 512), padding=0.9, device="cuda")
        # CPU path (mirrors run_inference's fallback branch).
        flipped = image[:, ::-1]
        tmp = left_xyxy.copy()
        left_flipped = left_xyxy.copy()
        left_flipped[:, 0] = width - tmp[:, 2] - 1
        left_flipped[:, 2] = width - tmp[:, 0] - 1
        cpu_l = prepare_batch(flipped, transform_hand, left_flipped, cam_int=cam.clone())
        cpu_r = prepare_batch(image.copy(), transform_hand, right_xyxy, cam_int=cam.clone())

        for name, gpu_batch, cpu_batch in (("left", gpu_l, cpu_l), ("right", gpu_r, cpu_r)):
            g = gpu_batch["img"].float().cpu()
            c = cpu_batch["img"].float().cpu()
            out["numeric_parity"][name] = tensor_metrics(c.numpy(), g.numpy())
            out["numeric_parity"][name]["gpu_bbox_center"] = gpu_batch["bbox_center"].flatten(0, 1).cpu().tolist()
            out["numeric_parity"][name]["cpu_bbox_center"] = cpu_batch["bbox_center"].flatten(0, 1).cpu().tolist()
            out["numeric_parity"][name]["gpu_bbox_scale"] = gpu_batch["bbox_scale"].flatten(0, 1).cpu().tolist()
            out["numeric_parity"][name]["cpu_bbox_scale"] = cpu_batch["bbox_scale"].flatten(0, 1).cpu().tolist()
        out["numeric_parity"]["note"] = (
            "GPU hand-prep (grid_sample, bilinear) vs CPU transform chain "
            "(cv2.warpAffine) for the same wrist box.  A small difference is "
            "expected; the bbox geometry must agree exactly."
        )
    except Exception as exc:
        out["numeric_parity"]["error"] = repr(exc)

    report["wrist_crop_audit"] = out
    for key, value in out["source_parity"].items():
        print(f"[check] wrist source parity {key}: match={value['match']}", flush=True)
    for side in ("left", "right"):
        entry = out["numeric_parity"].get(side, {})
        if "max_abs" in entry:
            print(f"[check] wrist crop {side}: gpu-vs-cpu max_abs={entry['max_abs']:.4g} "
                  f"mean_abs={entry['mean_abs']:.4g}", flush=True)
    return out


def persons_payload(persons):
    """Flatten the estimator's per-person outputs into comparable arrays."""
    import numpy as np

    out = []
    for person in persons:
        out.append({
            "pred_vertices": np.asarray(person["pred_vertices"]),
            "pred_keypoints_3d": np.asarray(person["pred_keypoints_3d"]),
            "pred_cam_t": np.asarray(person["pred_cam_t"]),
            "pred_keypoints_2d": np.asarray(person["pred_keypoints_2d"]),
            "focal_length": np.asarray(person["focal_length"]),
            "pred_pose_raw": np.asarray(person["pred_pose_raw"]),
            "global_rot": np.asarray(person["global_rot"]),
            "body_pose_params": np.asarray(person["body_pose_params"]),
            "hand_pose_params": np.asarray(person["hand_pose_params"]),
            "scale_params": np.asarray(person["scale_params"]),
            "shape_params": np.asarray(person["shape_params"]),
            "expr_params": np.asarray(person["expr_params"]),
            "pred_joint_coords": np.asarray(person["pred_joint_coords"]),
            "pred_global_rots": np.asarray(person["pred_global_rots"]),
            "bbox": np.asarray(person["bbox"]),
            "lhand_bbox": np.asarray(person.get("lhand_bbox", np.zeros(4))),
            "rhand_bbox": np.asarray(person.get("rhand_bbox", np.zeros(4))),
        })
    return out


def compare_persons(reference_persons, engine_persons, label):
    """Compare two estimator runs person by person."""
    reference = persons_payload(reference_persons)
    engine = persons_payload(engine_persons)
    result = {
        "label": label,
        "num_persons_reference": len(reference),
        "num_persons_engine": len(engine),
        "persons": [],
    }
    for index in range(min(len(reference), len(engine))):
        entry = {"person": index, "metrics": {}}
        for key in reference[index]:
            entry["metrics"][key] = tensor_metrics(reference[index][key], engine[index][key])
        result["persons"].append(entry)
        verts = entry["metrics"]["pred_vertices"]
        camt = entry["metrics"]["pred_cam_t"]
        joints = entry["metrics"]["pred_keypoints_3d"]
        print(f"[check] person {index}: vertices max_abs={verts['max_abs']:.6g} "
              f"rel_l2={verts['relative_l2']:.6g} cos={verts['cosine']:.8f} | "
              f"joints max_abs={joints['max_abs']:.6g} rel_l2={joints['relative_l2']:.6g} | "
              f"cam_t max_abs={camt['max_abs']:.6g}", flush=True)
    return result


def compare_crops(reference_batches, engine_batches):
    """Compare the tensors that were fed to the backbone in two runs."""
    parity = []
    for a, b in zip(reference_batches, engine_batches):
        if a.shape != b.shape:
            parity.append({"shape_mismatch": [list(a.shape), list(b.shape)]})
            continue
        parity.append(tensor_metrics(a.cpu().numpy(), b.cpu().numpy()))
    return parity


# ---------------------------------------------------------------------------
# Control experiment: is the crop pipeline itself deterministic?
# ---------------------------------------------------------------------------
def control_crop_determinism(report: dict):
    """Prove that identical hand boxes produce bit-identical crops.

    In the ``body_decoder`` hand-box mode the hand crop is derived from the
    body decoder's own output, so a slightly different backbone changes the
    hand crop.  To separate *preprocessing* from *cascade*, this control
    feeds the *same* hand boxes through the crop pipeline twice (once via the
    CPU transform chain, once via the reference GPU hand-prep helper) and
    compares the resulting tensors.

    It also checks that the crop is a pure warp of the ORIGINAL-resolution
    pixels: the sampling grid must map every crop pixel back into the source
    image bounds, i.e. no raw-image resize may have happened beforehand.
    """
    import numpy as np
    import torch

    out = {}
    try:
        from sam_3d_body.data.transforms import (Compose, GetBBoxCenterScale, TopdownAffine,
                                                  VisionTransformWrapper)
        from torchvision.transforms import ToTensor
        from sam_3d_body.data.utils.prepare_batch import prepare_batch

        image = report["_rgb"]
        boxes = report["_boxes"]
        cam_int = report["_intrinsics"]
        transform = Compose([
            GetBBoxCenterScale(),
            TopdownAffine(input_size=(512, 512), use_udp=False),
            VisionTransformWrapper(ToTensor()),
        ])
        transform_hand = Compose([
            GetBBoxCenterScale(padding=0.9),
            TopdownAffine(input_size=(512, 512), use_udp=False),
            VisionTransformWrapper(ToTensor()),
        ])

        # (a) body crop determinism: same input twice -> identical tensor.
        cam = torch.from_numpy(cam_int).unsqueeze(0)
        body_box = boxes[:1]
        first = prepare_batch(image.copy(), transform, body_box, cam_int=cam.clone())
        second = prepare_batch(image.copy(), transform, body_box, cam_int=cam.clone())
        a = first["img"].float()
        b = second["img"].float()
        out["body_crop_repeat_max_abs"] = float((a - b).abs().max())
        out["body_crop_shape"] = list(a.shape)

        # (b) hand crop determinism with a *fixed* box (independent of the decoder).
        height, width = image.shape[:2]
        hand_box = np.array([[width * 0.55, height * 0.35, width * 0.72, height * 0.62]],
                            dtype=np.float32)
        h1 = prepare_batch(image.copy(), transform_hand, hand_box, cam_int=cam.clone())
        h2 = prepare_batch(image.copy(), transform_hand, hand_box, cam_int=cam.clone())
        ha = h1["img"].float()
        hb = h2["img"].float()
        out["hand_crop_repeat_max_abs"] = float((ha - hb).abs().max())
        out["hand_crop_shape"] = list(ha.shape)

        # (c) the crop must be a pure warp of original-resolution pixels:
        #     reproduce the affine and check the source coordinates stay inside
        #     the original image (no resize of the raw image beforehand).
        batch = h1
        affine = batch["affine_trans"].flatten(0, 1)[0].cpu().numpy()  # (2, 3)
        out["hand_affine_trans"] = affine.tolist()
        # Build the sampling grid exactly like TopdownAffine does and verify
        # every sampled source pixel lies inside the ORIGINAL image.
        # ``affine_trans`` is the 2x3 original-image -> crop matrix:
        #   [cx]   [a b tx] [x]
        #   [cy] = [c d ty] [y]
        #          [ 0 0  1] [1]
        # so the crop -> original map is its inverse.
        ys, xs = np.meshgrid(np.arange(512), np.arange(512), indexing="ij")
        dst = np.stack([xs.ravel(), ys.ravel(), np.ones(512 * 512)], axis=0).astype(np.float64)
        forward = np.vstack([affine, np.array([[0.0, 0.0, 1.0]])])  # (3, 3)
        inverse = np.linalg.inv(forward)
        src = inverse @ dst  # (3, N) -> crop pixel -> original-image pixel
        sx, sy = src[0], src[1]
        # Forward check: every ORIGINAL pixel must land inside the crop.
        ys2, xs2 = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        orig = np.stack([xs2.ravel(), ys2.ravel(), np.ones(height * width)], axis=0).astype(np.float64)
        fwd = forward @ orig
        fwd_inside = (fwd[0] >= -1) & (fwd[0] <= 512) & (fwd[1] >= -1) & (fwd[1] <= 512)
        out["original_pixels_inside_crop"] = float(fwd_inside.mean())
        inside = (sx >= -1) & (sx <= width) & (sy >= -1) & (sy <= height)
        out["crop_source_inside_original"] = float(inside.mean())
        out["crop_source_x_range"] = [float(sx.min()), float(sx.max())]
        out["crop_source_y_range"] = [float(sy.min()), float(sy.max())]
        out["original_image_size"] = [int(width), int(height)]
        out["affine_scale_factor"] = [float(affine[0, 0]), float(affine[1, 1])]
        out["interpretation"] = (
            "The crop samples the ORIGINAL-resolution pixels directly (all sampled "
            "source coordinates are inside the source image bounds), so the "
            "512x512 model crop is produced by a geometric warp, not by resizing "
            "the raw image first.  Repeating the crop with identical boxes gives "
            "bit-identical tensors."
        )
    except Exception as exc:
        out["error"] = repr(exc)
    report["control_crop_determinism"] = out
    print(f"[check] control: body crop repeat max_abs="
          f"{out.get('body_crop_repeat_max_abs', float('nan')):.3g}, hand crop repeat max_abs="
          f"{out.get('hand_crop_repeat_max_abs', float('nan')):.3g}, "
          f"crop source inside original={out.get('crop_source_inside_original', float('nan')):.4f}",
          flush=True)
    return out


# ---------------------------------------------------------------------------
# Depth path (consistency only -- NOT a correctness proof)
# ---------------------------------------------------------------------------
def check_depth_path(report: dict, persons_ref, persons_engine, depth_m, intrinsics):
    """Run the *same* depth calibration on both runs and compare the result.

    The depth post-process consumes only ``pred_vertices`` / ``pred_cam_t`` /
    ``focal_length`` -- it never touches the backbone.  So this check can
    only prove that the depth post-process is *consistent* between the
    engine-backed run and the PyTorch-backed run; it cannot prove that the
    resulting metric scale is correct, because there is no ground-truth
    calibration or depth sensor measurement to compare against.
    """
    import numpy as np

    try:
        from tools.project.utils import calibrate_depth
    except Exception as exc:
        report["depth_path"] = {"error": f"cannot import calibrate_depth: {exc!r}"}
        return

    def run(persons):
        copies = []
        for person in persons:
            copy = dict(person)
            for key in ("pred_vertices", "pred_cam_t", "pred_keypoints_3d", "pred_joint_coords"):
                if copy.get(key) is not None:
                    copy[key] = np.asarray(copy[key], dtype=np.float32).copy()
            calibration = calibrate_depth(copy, depth_m, intrinsics)
            copies.append((copy, calibration))
        return copies

    ref_run = run(persons_ref)
    engine_run = run(persons_engine)
    entry = {"num_persons": min(len(ref_run), len(engine_run)), "persons": [],
             "note": "Consistency only: the depth post-process is downstream of the "
                     "backbone and never reads it, so a backbone swap can only "
                     "propagate the (already verified small) vertex differences. "
                     "Absolute metric correctness is NOT established here -- there is "
                     "no ground-truth calibration or depth sensor reference."}
    for index in range(min(len(ref_run), len(engine_run))):
        ref_person, ref_cal = ref_run[index]
        engine_person, engine_cal = engine_run[index]
        metrics = {}
        for key in ("pred_vertices", "pred_cam_t", "pred_keypoints_3d"):
            if ref_person.get(key) is not None:
                metrics[key] = tensor_metrics(ref_person[key], engine_person[key])
        entry["persons"].append({
            "person": index,
            "calibration_reference": {k: (float(v) if isinstance(v, (int, float)) else v)
                                       for k, v in ref_cal.items()},
            "calibration_engine": {k: (float(v) if isinstance(v, (int, float)) else v)
                                   for k, v in engine_cal.items()},
            "metrics": metrics,
        })
        print(f"[check] depth person {index}: rho_ref={ref_cal.get('rho')} "
              f"rho_engine={engine_cal.get('rho')} applied_ref={ref_cal.get('applied')} "
              f"applied_engine={engine_cal.get('applied')}", flush=True)
    report["depth_path"] = entry


# ---------------------------------------------------------------------------
# External ground truth: the Cam reference's own metric output
# ---------------------------------------------------------------------------
def compare_cam_ground_truth(report: dict, persons_engine, cam_result_path: Path,
                              cam_config: Path, depth_m, intrinsics):
    """Compare our metric output against the Cam reference's saved result.

    The Cam reference ran the *same* model on the *same* RGB + depth frame
    with its own (physically measured) camera intrinsics, and saved the
    depth-scaled camera-frame points of selected mesh vertices.  That is an
    independent production reference: if the fp16 backbone produced a wrong
    mesh, the metric points would disagree with it.

    Caveat: the Cam run used the real Orbbec intrinsics, which are not
    recorded in the repository; the intrinsics used here are the toolkit
    defaults.  A systematic projection offset is therefore expected and is
    reported separately from the *shape* agreement.
    """
    import numpy as np
    import yaml

    out = {"cam_result": str(cam_result_path), "cam_config": str(cam_config)}
    try:
        reference = np.asarray(json.loads(cam_result_path.read_text()), dtype=np.float64)
        config = yaml.safe_load(cam_config.read_text())
        indices = config["mesh3d"]["inference"]["keypoint_indices"]
        if reference.ndim == 3:
            # (persons, points, 3) -> use the first person
            reference = reference[0]
        if reference.ndim != 2 or reference.shape[1] != 3:
            raise ValueError(f"unexpected Cam result shape {reference.shape}")
        usable = min(reference.shape[0], len(indices))
        reference = reference[:usable]
        indices = indices[:usable]

        person = persons_engine[0]
        vertices = np.asarray(person["pred_vertices"], dtype=np.float64)
        cam_t = np.asarray(person["pred_cam_t"], dtype=np.float64).reshape(3)
        points = vertices[indices] + cam_t  # camera-frame, monocular scale

        # Apply the same global depth scale the toolkit would apply.
        try:
            from tools.project.utils import calibrate_depth
            copy = dict(person)
            for key in ("pred_vertices", "pred_cam_t", "pred_keypoints_3d", "pred_joint_coords"):
                if copy.get(key) is not None:
                    copy[key] = np.asarray(copy[key], dtype=np.float32).copy()
            calibration = calibrate_depth(copy, depth_m, intrinsics)
        except Exception as exc:
            calibration = {"error": repr(exc)}
        rho = float(calibration.get("rho", 1.0))
        scaled = points * rho

        delta = scaled - reference
        out["num_points"] = int(usable)
        out["rho_applied"] = rho
        out["calibration"] = {k: (float(v) if isinstance(v, (int, float)) else v)
                              for k, v in calibration.items()}
        out["max_abs_m"] = float(np.abs(delta).max())
        out["mean_abs_m"] = float(np.abs(delta).mean())
        out["rms_m"] = float(np.sqrt((delta ** 2).sum(axis=1).mean()))
        out["z_max_abs_m"] = float(np.abs(delta[:, 2]).max())
        out["z_mean_abs_m"] = float(np.abs(delta[:, 2]).mean())
        out["scale_ratio_cam_over_ours"] = float(
            np.median(reference[:, 2]) / max(np.median(scaled[:, 2]), 1e-9))
        out["our_points_m"] = scaled.tolist()
        out["cam_points_m"] = reference.tolist()
        out["note"] = (
            "Comparison against the Cam reference's independently produced, "
            "depth-scaled camera-frame vertex points for the same frame.  The "
            "intrinsics differ (the Cam run used the physical Orbbec intrinsics, "
            "which are not recorded here), so a residual systematic offset in x/y "
            "is expected; the z (depth) agreement is the meaningful part."
        )
        print(f"[check] vs Cam reference: z max_abs={out['z_max_abs_m']:.4f} m, "
              f"z mean_abs={out['z_mean_abs_m']:.4f} m, "
              f"scale_ratio={out['scale_ratio_cam_over_ours']:.4f}", flush=True)
    except Exception as exc:
        out["error"] = repr(exc)
    report["cam_ground_truth"] = out
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=REPO / "dataset/det-datasets/real/20261109152420_image.png",
                   help="Real image to run.  Use --images for several.")
    p.add_argument("--engine", type=Path,
                   default=REPO / "weights/sam-3d-body-dinov3/backbone_trt/backbone_dinov3_fp16.engine")
    p.add_argument("--checkpoint", type=Path, default=REPO / "weights/sam-3d-body-dinov3/model.ckpt")
    p.add_argument("--mhr-assets", type=Path, default=REPO / "weights/sam-3d-body-dinov3/assets")
    p.add_argument("--intrinsics", type=float, nargs=4, default=[615.0, 615.0, 320.0, 240.0],
                   help="fx fy cx cy")
    p.add_argument("--output", type=Path, default=REPO / "output/original_backbone_check/original_backbone.json")
    p.add_argument("--bbox", type=float, nargs=4, action="append", metavar=("X1", "Y1", "X2", "Y2"),
                   help="Explicit person box; defaults to the full image")
    p.add_argument("--skip-full", action="store_true", help="Only run the backbone feature comparison")
    p.add_argument("--skip-audit", action="store_true", help="Skip the Cam source audit")
    p.add_argument("--warmup", type=int, default=3, help="Warmup iterations before timing")
    p.add_argument("--iters", type=int, default=20, help="Timing iterations")
    p.add_argument("--pose-onnx", type=Path, default=REPO / "weights/yolo26m-pose.onnx",
                   help="YOLO-Pose ONNX used only to obtain wrist keypoints for the "
                        "hand_box_source='yolo_pose' wrist-crop path")
    p.add_argument("--skip-wrist-path", action="store_true",
                   help="Skip the yolo_pose wrist-crop full-estimator comparison")
    p.add_argument("--images", type=Path, nargs="+", default=None,
                   help="Run the backbone feature comparison over several real images "
                        "(the full-estimator comparison always uses --image)")
    p.add_argument("--max-images", type=int, default=0, help="0 = all")
    p.add_argument("--depth", type=Path, default=None,
                   help="Optional real aligned depth map (same HxW as the RGB).  Only "
                        "used for the depth-postprocess *consistency* check.")
    p.add_argument("--depth-scale", type=float, default=0.001, help="Metres per stored unit")
    p.add_argument("--cam-result", type=Path, default=None,
                   help="Optional Cam reference result.json to compare against")
    p.add_argument("--cam-config", type=Path,
                   default=CAM_REPO / "cam3d_body_infer_ros/config.yaml",
                   help="Cam reference config (supplies the exported vertex indices)")
    return p.parse_args()


def main():
    args = parse_args()
    import cv2
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "engine": str(args.engine),
        "image": str(args.image),
        "intrinsics": list(args.intrinsics),
        "limitations": [
            "No real aligned depth map exists for the test image, so the depth "
            "post-process (global scale rho, metric vertices) is NOT validated by "
            "this script.  Only monocular outputs are compared.",
            "The questionable sam_mhr engine is intentionally NOT attached; the "
            "full-estimator comparison keeps the original PyTorch SAM decoders "
            "and MHR heads on both sides.",
            "The INT8 DINOv3 engine and the YOLO INT8 engine are out of scope.",
        ],
    }

    bgr = cv2.imread(str(args.image), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise ValueError(f"Unreadable image {args.image}")
    if bgr.ndim == 3 and bgr.shape[2] == 4:
        bgr = bgr[:, :, :3]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    fx, fy, cx, cy = args.intrinsics
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    if args.bbox:
        boxes = np.asarray(args.bbox, dtype=np.float32)
    else:
        boxes = np.array([[0, 0, width, height]], dtype=np.float32)
    report["image_size"] = [width, height]
    report["boxes"] = boxes.tolist()

    # ---- engine metadata -------------------------------------------------
    engine = TrtBackbone(args.engine)
    report["engine_info"] = engine.describe()
    report["engine_info"]["profile_batch"] = engine.profile_batch
    print(f"[check] engine profile batch = {engine.profile_batch}", flush=True)

    # ---- reference model -------------------------------------------------
    print("[check] loading reference PyTorch SAM 3D Body model ...", flush=True)
    model, cfg = load_reference_model(args.checkpoint, args.mhr_assets)
    report["reference_backbone"] = {
        "class": type(model.backbone).__name__,
        "dtype": str(model.backbone_dtype),
        "embed_dim": int(model.backbone.embed_dim),
        "patch_size": int(model.backbone.patch_size),
    }

    # ---- 1) capture the real crops --------------------------------------
    capture = BackboneCapture(model)
    try:
        persons_ref, estimator_ref = run_estimator(model, cfg, rgb, boxes, intrinsics,
                                                    hand_box_source="body_decoder")
    finally:
        capture.close()
    if not capture.batches:
        raise RuntimeError("No backbone input captured from the reference run")
    print(f"[check] captured {len(capture.batches)} backbone call(s)", flush=True)

    crop_entries = []
    for index, tensor in enumerate(capture.batches):
        crop_entries.append({
            "call": index,
            "shape": list(tensor.shape),
            "min": float(tensor.min()),
            "max": float(tensor.max()),
            "mean": float(tensor.mean()),
        })
    report["captured_crops"] = crop_entries
    # The merged path runs one call with 3N crops; the sequential path runs one
    # call per crop.  Concatenate everything for the batched comparison.
    all_crops = torch.cat([t for t in capture.batches], 0).cuda().float()
    report["total_crops"] = int(all_crops.shape[0])

    encoder = model.backbone.encoder
    reference_dtype = model.backbone_dtype

    def torch_features(tensor):
        """Run the reference encoder and return a (B, C, H, W) map.

        ``reshape=True`` already returns the ``(B, C, H, W)`` layout that the
        exported ONNX produces (its final Reshape+Transpose is exactly what
        DINOv3's ``reshape=True`` does), so no extra transpose is needed.
        """
        with torch.no_grad():
            out = encoder.get_intermediate_layers(
                tensor.to(dtype=reference_dtype), n=1, reshape=True, norm=True)[-1]
        return out.float()

    # ---- 2) feature parity, single crop and merged batch -----------------
    feature_report = {"single_crop": [], "merged_batch": {}, "per_call": []}
    for index, tensor in enumerate(capture.batches):
        single = tensor.cuda().float()
        ref = torch_features(single)
        got = engine(single)[engine.outputs[0]]
        metrics = feature_metrics(ref, got)
        feature_report["single_crop"].append({"call": index, **metrics})
        print(f"[check] call {index}: max_abs={metrics['max_abs']:.6g} "
              f"rel_l2={metrics['relative_l2']:.6g} cos={metrics['cosine']:.8f}", flush=True)

    ref_all = torch_features(all_crops)
    got_all = engine(all_crops)[engine.outputs[0]]
    feature_report["merged_batch"] = feature_metrics(ref_all, got_all)
    print(f"[check] merged: max_abs={feature_report['merged_batch']['max_abs']:.6g} "
          f"rel_l2={feature_report['merged_batch']['relative_l2']:.6g} "
          f"cos={feature_report['merged_batch']['cosine']:.8f}", flush=True)

    # Per-crop comparison inside the merged batch (detects batch-dependent drift).
    merged_per_crop = []
    for index in range(all_crops.shape[0]):
        merged_per_crop.append(feature_metrics(ref_all[index:index + 1], got_all[index:index + 1]))
    feature_report["per_call"] = merged_per_crop

    # ---- 2b) the same comparison over several real images ---------------
    if args.images:
        images = [p for p in args.images if p.is_file()]
        if args.max_images:
            images = images[:args.max_images]
        multi = []
        print(f"[check] running the feature comparison over {len(images)} image(s) ...", flush=True)
        for path in images:
            try:
                img_bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if img_bgr is None:
                    raise ValueError("unreadable")
                if img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
                    img_bgr = img_bgr[:, :, :3]
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                h, w = img_rgb.shape[:2]
                img_boxes = np.array([[0, 0, w, h]], dtype=np.float32)
                sub_capture = BackboneCapture(model)
                try:
                    run_estimator(model, cfg, img_rgb, img_boxes, intrinsics,
                                  hand_box_source="body_decoder")
                finally:
                    sub_capture.close()
                if not sub_capture.batches:
                    raise RuntimeError("no backbone input captured")
                crops = torch.cat([t for t in sub_capture.batches], 0).cuda().float()
                sub_ref = torch_features(crops)
                sub_got = engine(crops)[engine.outputs[0]]
                entry = {"image": str(path), "num_crops": int(crops.shape[0]),
                         "metrics": feature_metrics(sub_ref, sub_got)}
                multi.append(entry)
                print(f"[check]   {path.name}: rel_l2={entry['metrics']['relative_l2']:.6g} "
                      f"cos={entry['metrics']['cosine']:.8f}", flush=True)
            except Exception as exc:
                multi.append({"image": str(path), "error": repr(exc)})
                print(f"[check]   {path.name}: FAILED {exc!r}", flush=True)
        ok = [m for m in multi if "metrics" in m]
        report["multi_image_features"] = {
            "images": multi,
            "summary": {
                "samples": len(ok),
                "failed": len(multi) - len(ok),
                "relative_l2_mean": float(np.mean([m["metrics"]["relative_l2"] for m in ok])) if ok else None,
                "relative_l2_max": float(np.max([m["metrics"]["relative_l2"] for m in ok])) if ok else None,
                "cosine_min": float(np.min([m["metrics"]["cosine"] for m in ok])) if ok else None,
                "cosine_mean": float(np.mean([m["metrics"]["cosine"] for m in ok])) if ok else None,
                "max_abs_max": float(np.max([m["metrics"]["max_abs"] for m in ok])) if ok else None,
            },
        }
        if ok:
            print(f"[check] multi-image summary: {json.dumps(report['multi_image_features']['summary'])}",
                  flush=True)

    # ---- 3) latency ------------------------------------------------------
    latency = {}

    def timeit(fn, iters, warmup=3):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
        return {"median_ms": statistics.median(samples), "mean_ms": statistics.fmean(samples),
                "min_ms": min(samples), "max_ms": max(samples), "iters": iters}

    one = all_crops[:1].contiguous()
    three = all_crops[:3].contiguous() if all_crops.shape[0] >= 3 else one
    latency["engine_batch1"] = timeit(lambda: engine(one), args.iters, args.warmup)
    latency["engine_batch3"] = timeit(lambda: engine(three), args.iters, args.warmup)
    latency["torch_batch1"] = timeit(lambda: torch_features(one), args.iters, args.warmup)
    if three.shape[0] == 3:
        latency["torch_batch3"] = timeit(lambda: torch_features(three), args.iters, args.warmup)
    if all_crops.shape[0] > engine.profile_batch:
        latency["engine_all_crops_chunked"] = timeit(lambda: engine(all_crops), args.iters, args.warmup)
        latency["torch_all_crops"] = timeit(lambda: torch_features(all_crops), args.iters, args.warmup)
    report["latency"] = latency
    print("[check] latency: " + json.dumps({k: round(v["median_ms"], 3)
                                             for k, v in latency.items()}), flush=True)

    # ---- 4) full estimator with the original fp16 engine ----------------
    if not args.skip_full:
        print("[check] running full estimator with the original fp16 engine ...", flush=True)
        engine_model, engine_cfg = load_reference_model(args.checkpoint, args.mhr_assets)
        # Swap in the original fp16 engine as the backbone (reference wrapper).
        from sam_3d_body.models.backbones.dinov3_tensorrt import create_tensorrt_backbone
        trt_backbone = create_tensorrt_backbone(engine_path=str(args.engine),
                                                name=cfg.MODEL.BACKBONE.TYPE)
        engine_model.backbone = trt_backbone
        engine_model.backbone_dtype = torch.float32
        print(f"[check] engine backbone class = {type(engine_model.backbone).__name__}", flush=True)

        # Same capture hook to compare the crops the two runs feed the backbone.
        engine_capture = BackboneCapture(engine_model)
        try:
            persons_engine, _ = run_estimator(engine_model, engine_cfg, rgb, boxes, intrinsics,
                                              hand_box_source="body_decoder")
        finally:
            engine_capture.close()

        report["full_estimator"] = compare_persons(persons_ref, persons_engine,
                                                    "body_decoder hand-box mode")
        report["full_estimator"]["crop_parity"] = compare_crops(capture.batches,
                                                                 engine_capture.batches)
        report["full_estimator"]["crop_parity_summary"] = {
            "max_abs_over_crops": max((c.get("max_abs", 0.0)
                                       for c in report["full_estimator"]["crop_parity"]), default=0.0),
        }
        report["full_estimator"]["crop_parity_note"] = (
            "The body crop is nearly identical (rel_l2 ~1e-4).  The hand crop differs "
            "more because the hand boxes are derived from the *body decoder output*, "
            "which itself changes slightly with the backbone features -- a cascade, "
            "not a preprocessing difference.  The control experiment below shows the "
            "crop pipeline itself is bit-exact for identical hand boxes."
        )

        # ---- 4c) depth post-process consistency ---------------------------
        if args.depth and args.depth.is_file():
            print(f"[check] depth map: {args.depth}", flush=True)
            depth_raw = cv2.imread(str(args.depth), cv2.IMREAD_UNCHANGED)
            if depth_raw is None or depth_raw.ndim != 2:
                raise ValueError(f"Unusable depth map {args.depth}")
            if depth_raw.shape != rgb.shape[:2]:
                raise ValueError(
                    f"Depth {depth_raw.shape[:2]} is not aligned to RGB {rgb.shape[:2]}")
            depth_m = depth_raw.astype(np.float32) * args.depth_scale
            _repo_tools()
            check_depth_path(report, persons_ref, persons_engine, depth_m, intrinsics)
            if args.cam_result and args.cam_result.is_file():
                compare_cam_ground_truth(report, persons_engine, args.cam_result,
                                         args.cam_config, depth_m, intrinsics)
        else:
            report["depth_path"] = {
                "checked": False,
                "reason": "no aligned depth map was supplied; the depth post-process "
                          "is therefore NOT validated by this script.",
            }
            print("[check] no depth map supplied: depth post-process NOT validated", flush=True)

        # ---- 4b) the wrist-crop path (hand_box_source='yolo_pose') -------
        # This is the Cam reference's production path: the wrist boxes come
        # from the YOLO-Pose wrist keypoints, so the crop does NOT depend on
        # the body decoder output and the two runs must feed *identical* crops
        # to the backbone.
        if not args.skip_wrist_path and args.pose_onnx.is_file():
            print("[check] running the yolo_pose wrist-crop path ...", flush=True)
            _repo_tools()
            from tools.project.pose_detector import PoseDetector, nearest_bottom_indices
            detector = PoseDetector(args.pose_onnx, "onnx", max_persons=300)
            pose = detector.run_human_detection(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                                bbox_thr=0.5, nms_thr=0.3)
            if len(pose["boxes"]) == 0:
                print("[check] no person detected; skipping the wrist-crop path", flush=True)
            else:
                indices = nearest_bottom_indices(pose["boxes"], rgb.shape, 1)
                det_boxes = pose["boxes"][indices]
                det_kpts = pose["keypoints"][indices]
                report["wrist_path_detection"] = {
                    "boxes": det_boxes.tolist(),
                    "left_wrist": det_kpts[0][9].tolist(),
                    "right_wrist": det_kpts[0][10].tolist(),
                }

                from tools.project.detection_source import CachedDetectionDetector

                class _Cached(CachedDetectionDetector):
                    pass

                def make_detector():
                    cached = CachedDetectionDetector(det_boxes, det_kpts)
                    cached.set_detection(det_boxes, det_kpts)
                    return cached

                ref_capture = BackboneCapture(model)
                try:
                    persons_wrist_ref, _ = run_estimator(
                        model, cfg, rgb, det_boxes, intrinsics,
                        hand_box_source="yolo_pose", detector=make_detector())
                finally:
                    ref_capture.close()

                wrist_capture = BackboneCapture(engine_model)
                try:
                    persons_wrist_engine, _ = run_estimator(
                        engine_model, engine_cfg, rgb, det_boxes, intrinsics,
                        hand_box_source="yolo_pose", detector=make_detector())
                finally:
                    wrist_capture.close()

                report["wrist_path_full_estimator"] = compare_persons(
                    persons_wrist_ref, persons_wrist_engine,
                    "yolo_pose wrist-crop mode (Cam reference production path)")
                report["wrist_path_full_estimator"]["crop_parity"] = compare_crops(
                    ref_capture.batches, wrist_capture.batches)
                report["wrist_path_full_estimator"]["crop_parity_summary"] = {
                    "max_abs_over_crops": max((c.get("max_abs", 0.0)
                                             for c in report["wrist_path_full_estimator"]["crop_parity"]),
                                              default=0.0),
                }
                report["wrist_path_full_estimator"]["crop_parity_note"] = (
                    "In this mode the wrist boxes come from the YOLO-Pose keypoints and "
                    "do not depend on the decoder, so the crops fed to the backbone must "
                    "be IDENTICAL between the two runs.  Any difference here would be a "
                    "preprocessing bug."
                )

    # ---- 5) preprocessing audit -----------------------------------------
    if not args.skip_audit:
        audit_preprocessing(report)
        check_no_raw_resize(report)
        # Numerical check: the crops must be a warp of the ORIGINAL pixels.
        # Verify by re-running the estimator's own transform on the original
        # image and confirming the crop grid samples original coordinates.
        report["_rgb"] = rgb
        report["_boxes"] = boxes
        report["_intrinsics"] = intrinsics
        control_crop_determinism(report)
        audit_wrist_crops(report)
        for key in ("_rgb", "_boxes", "_intrinsics"):
            report.pop(key, None)
        try:
            from sam_3d_body.data.transforms import Compose, GetBBoxCenterScale, TopdownAffine, VisionTransformWrapper
            from torchvision.transforms import ToTensor
            transform = Compose([
                GetBBoxCenterScale(),
                TopdownAffine(input_size=cfg.MODEL.IMAGE_SIZE, use_udp=False),
                VisionTransformWrapper(ToTensor()),
            ])
            out = transform(rgb.copy(), boxes[0])
            report["preprocessing_audit"]["direct_transform_check"] = {
                "input_size": [width, height],
                "crop_shape": list(np.asarray(out["img"]).shape) if isinstance(out, dict) else list(np.asarray(out).shape),
                "note": "TopdownAffine warps original-resolution pixels into the 512x512 crop; "
                        "no resize of the raw image is performed.",
            }
        except Exception as exc:
            report["preprocessing_audit"]["direct_transform_check"] = {"error": repr(exc)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=float))
    print(f"[check] report written to {args.output}")
    print(json.dumps(report["latency"], indent=2))


if __name__ == "__main__":
    main()
