"""Consolidated ``sam_mhr`` export: one graph for body + hand + MHR.

This module implements the export side of the unified ``sam_mhr`` engine that
replaces the former zoo of per-layer engines (6 body decoder layers, 6 hand
decoder layers and 2 separate MHR engines) with a single FP16 TensorRT engine.

The exported graph
-----------------
The graph evaluates the **body** decoder branch and the **hand** decoder branch
*at the same time*, and additionally exposes the dense MHR evaluator as a
standalone entry point. Both branches are always computed; the caller reads
whichever outputs it needs. That mirrors the reference merged-batch path,
which runs the backbone over ``3N`` crops and then routes the body crops to
``model.decoder`` and the hand crops to ``model.decoder_hand``.

Per-branch inputs (the runtime contract of ``tools/project/runtime.py``)::

    {branch}_features      backbone embeddings for the branch crop   [B, C, H, W]
    {branch}_prompts       prompt points (x, y, label)               [B, P, 3]
    {branch}_condition     CLIFF condition vector                    [B, 3]
    {branch}_ray           camera ray condition                      [B, 2, 512, 512]
    {branch}_bbox_center   crop centre in original-image pixels      [B, 2]
    {branch}_bbox_scale    crop size in original-image pixels         [B, 2]
    {branch}_ori_img_size  original image size (width, height)        [B, 2]
    {branch}_affine_trans  crop -> full-image warp matrix             [B, 2, 3]
    {branch}_img_size      model crop size (512, 512)                 [B, 2]
    {branch}_cam_int       camera intrinsics                          [B, 3, 3]

Standalone MHR inputs (used by the post-IK re-skin)::

    mhr_shape_params  [N, 45]
    mhr_model_params  [N, 204]
    mhr_expr_params   [N, 72]

Outputs::

    {branch}_tokens                     decoder tokens   [B, T, 1024]
    {branch}_{key}                      one tensor per manifest output key
    mhr_vertices                        [N, 18439, 3]
    mhr_skeleton                        [N, 127, 8]

Parity
------
The branch implementation is a faithful transcription of the reference
``SAM3DBody.forward_decoder`` / ``forward_decoder_hand`` methods, and the MHR
evaluator is the already validated dense ``ExportableMHR``. The export driver
compares the transcription against the live reference model before anything is
written, and the exported ONNX is compared against the same reference
afterwards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import nn


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def configure_export_environment() -> None:
    """Force the deterministic, export-friendly code path of the source model.

    The source repository reads these switches at import time, so they must be
    set before ``sam_3d_body`` is imported.
    """
    import os

    for name in (
        "USE_TRT_BACKBONE",
        "USE_COMPILE",
        "USE_COMPILE_BACKBONE",
        "DECODER_COMPILE",
        "INTERM_COMPILE",
        "MHR_USE_CUDA_GRAPH",
        "INTERM_TIMING",
    ):
        os.environ[name] = "0"
    # Use the supplied, exportable TorchScript MHR asset instead of momentum.
    os.environ["MOMENTUM_ENABLED"] = "0"
    # Keep every layer in fp32 inside the exported graph; TensorRT performs the
    # FP16 conversion when the engine is built.
    os.environ["LAYER_DTYPE"] = "fp32"
    # Debug chatter slows the export down and floods the log.
    os.environ["DEBUG_NAN"] = "0"


# --------------------------------------------------------------------------- #
# Contract constants (must match tools/project/runtime.py)
# --------------------------------------------------------------------------- #
#: Geometry fields the graph consumes, in the order the exporter records them.
GEOMETRY_FIELDS = ("bbox_center", "bbox_scale", "ori_img_size",
                   "affine_trans", "img_size", "cam_int")

#: Number of prompt points the exported graph is traced with.
PROMPT_COUNT = 1

#: Dummy prompt used by the reference initial pass (``label = -2`` == invalid).
DUMMY_PROMPT = (0.0, 0.0, -2.0)

#: Regression outputs the reference decoder returns for each branch.
#:
#: These are the keys of the reference ``MHRHead.forward`` output dict plus the
#: camera head's ``pred_cam``. The runtime needs them to rebuild the pose.
BRANCH_OUTPUT_KEYS = (
    "pred_pose_raw",
    "global_rot",
    "body_pose",
    "shape",
    "scale",
    "hand",
    "face",
    "pred_keypoints_3d",
    "pred_vertices",
    "pred_joint_coords",
    "joint_global_rots",
    "mhr_model_params",
    "pred_cam",
)


# --------------------------------------------------------------------------- #
# Branch description
# --------------------------------------------------------------------------- #
class BranchSpec:
    """Static description of one decoder branch (body or hand).

    The body and hand branches are structurally identical but use *separate*
    weights: separate ``TransformerDecoderLayer`` stacks, separate
    token-embedding MLPs, separate ``MHRHead`` regression heads and separate
    PE layers. Only the prompt encoder and the MHR asset are shared. Keeping
    the branches apart inside one graph therefore preserves the reference
    numerics while still delivering a single engine.
    """

    def __init__(self, name: str, decoder_attr: str, head_pose_attr: str,
                 head_camera_attr: str, init_pose_attr: str, init_camera_attr: str,
                 init_to_token_attr: str, prev_to_token_attr: str,
                 ray_cond_attr: str, pe_attr: Optional[str]):
        self.name = name
        self.decoder_attr = decoder_attr
        self.head_pose_attr = head_pose_attr
        self.head_camera_attr = head_camera_attr
        self.init_pose_attr = init_pose_attr
        self.init_camera_attr = init_camera_attr
        self.init_to_token_attr = init_to_token_attr
        self.prev_to_token_attr = prev_to_token_attr
        self.ray_cond_attr = ray_cond_attr
        self.pe_attr = pe_attr

    def decoder(self, model) -> nn.Module:
        return getattr(model, self.decoder_attr)

    def head_pose(self, model) -> nn.Module:
        return getattr(model, self.head_pose_attr)

    def head_camera(self, model) -> Optional[nn.Module]:
        return getattr(model, self.head_camera_attr, None)

    def has_init_camera(self, model) -> bool:
        return hasattr(model, self.init_camera_attr)


BODY = BranchSpec(
    name="body",
    decoder_attr="decoder",
    head_pose_attr="head_pose",
    head_camera_attr="head_camera",
    init_pose_attr="init_pose",
    init_camera_attr="init_camera",
    init_to_token_attr="init_to_token_mhr",
    prev_to_token_attr="prev_to_token_mhr",
    ray_cond_attr="ray_cond_emb",
    pe_attr=None,  # the body branch uses the shared prompt encoder PE
)

HAND = BranchSpec(
    name="hand",
    decoder_attr="decoder_hand",
    head_pose_attr="head_pose_hand",
    head_camera_attr="head_camera_hand",
    init_pose_attr="init_pose_hand",
    init_camera_attr="init_camera_hand",
    init_to_token_attr="init_to_token_mhr_hand",
    prev_to_token_attr="prev_to_token_mhr_hand",
    ray_cond_attr="ray_cond_emb_hand",
    pe_attr="hand_pe_layer",
)


# --------------------------------------------------------------------------- #
# Branch module
# --------------------------------------------------------------------------- #
class BranchModule(nn.Module):
    """One decoder branch: token build-up, decoder stack and regression heads.

    The implementation is a faithful transcription of the reference
    ``SAM3DBody.forward_decoder`` / ``forward_decoder_hand`` methods, minus the
    pieces that only support the intermediate-prediction bookkeeping. The
    reference re-runs the MHR head at every intermediate layer; the exported
    graph keeps the *final* prediction, which is what the reference returns and
    what the downstream IK stage consumes.

    The camera projection of the reference is reproduced here as well, because
    the downstream IK stage needs ``pred_keypoints_2d`` / ``pred_cam_t``.
    """

    def __init__(self, model, spec: BranchSpec, mhr_module: nn.Module):
        super().__init__()
        self.spec = spec
        # Registered as real submodules so torch.onnx.export inlines them.
        self.decoder = spec.decoder(model)
        self.head_pose = spec.head_pose(model)
        self.head_camera = spec.head_camera(model)
        self.mhr = mhr_module

        self.init_to_token = getattr(model, spec.init_to_token_attr)
        self.prev_to_token = getattr(model, spec.prev_to_token_attr)
        self.ray_cond_emb = getattr(model, spec.ray_cond_attr)
        self.prompt_encoder = model.prompt_encoder
        self.prompt_to_token = model.prompt_to_token
        self.hand_box_embedding = model.hand_box_embedding
        self.keypoint_embedding = model.keypoint_embedding
        self.keypoint3d_embedding = model.keypoint3d_embedding
        self.cfg = model.cfg
        if spec.pe_attr is not None:
            self.hand_pe_layer = getattr(model, spec.pe_attr)

        # ``init_pose`` / ``init_camera`` are plain parameters of the model.
        self.init_pose = getattr(model, spec.init_pose_attr)
        self.init_camera = (getattr(model, spec.init_camera_attr)
                            if spec.has_init_camera(model) else None)

    # ------------------------------------------------------------------ #
    def _image_augment(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Positional encoding of the image tokens for this branch.

        The reference only crops the dense PE for the ViT backbones, which
        assume a different aspect ratio than their feature map. The DINOv3
        backbone uses the feature map size unchanged.
        """
        backbone_type = self.cfg.MODEL.BACKBONE.TYPE
        if backbone_type in ("vit_hmr", "vit", "vit_b", "vit_l"):
            size, crop = (16, 16), (2, -2)
        elif backbone_type in ("vit_hmr_512_384",):
            size, crop = (32, 32), (4, -4)
        else:
            size, crop = embeddings.shape[-2:], None

        if self.spec.pe_attr is None:
            # Body branch: the shared prompt encoder owns the dense PE.
            pe = self.prompt_encoder.get_dense_pe(size)
        else:
            # Hand branch: a dedicated PE layer.
            pe = self.hand_pe_layer(size).unsqueeze(0)

        if crop is not None:
            pe = pe[:, :, :, crop[0]:crop[1]]
        return pe

    def _build_tokens(self, keypoints: torch.Tensor, condition: Optional[torch.Tensor]):
        """Build the decoder token sequence exactly like the reference."""
        batch_size = keypoints.shape[0]

        init_pose = self.init_pose.weight.expand(batch_size, -1).unsqueeze(1)
        if self.init_camera is not None:
            init_camera = self.init_camera.weight.expand(batch_size, -1).unsqueeze(1)
            init_estimate = torch.cat([init_pose, init_camera], dim=-1)
        else:
            init_estimate = init_pose

        if condition is not None:
            init_input = torch.cat([condition.view(batch_size, 1, -1), init_estimate], dim=-1)
        else:
            init_input = init_estimate

        token_embeddings = self.init_to_token(init_input).view(batch_size, 1, -1)
        num_pose_token = token_embeddings.shape[1]

        prev_estimate = init_estimate
        prev_embeddings = self.prev_to_token(prev_estimate).view(batch_size, 1, -1)

        prompt_embeddings, _prompt_mask = self.prompt_encoder(keypoints=keypoints)
        prompt_embeddings = self.prompt_to_token(prompt_embeddings)

        token_embeddings = torch.cat(
            [token_embeddings, prev_embeddings, prompt_embeddings], dim=1)

        token_augment = torch.zeros_like(token_embeddings)
        token_augment[:, [num_pose_token]] = prev_embeddings
        token_augment[:, (num_pose_token + 1):] = prompt_embeddings
        token_mask = None

        if self.cfg.MODEL.DECODER.get("DO_HAND_DETECT_TOKENS", False):
            token_embeddings = torch.cat(
                [token_embeddings,
                 self.hand_box_embedding.weight[None, :, :].repeat(batch_size, 1, 1)],
                dim=1)
            token_augment = torch.cat(
                [token_augment,
                 torch.zeros_like(token_embeddings[:, token_augment.shape[1]:, :])],
                dim=1)

        if self.cfg.MODEL.DECODER.get("DO_KEYPOINT_TOKENS", False):
            token_embeddings = torch.cat(
                [token_embeddings,
                 self.keypoint_embedding.weight[None, :, :].repeat(batch_size, 1, 1)],
                dim=1)
            token_augment = torch.cat(
                [token_augment,
                 torch.zeros_like(token_embeddings[:, token_augment.shape[1]:, :])],
                dim=1)

        if self.cfg.MODEL.DECODER.get("DO_KEYPOINT3D_TOKENS", False):
            token_embeddings = torch.cat(
                [token_embeddings,
                 self.keypoint3d_embedding.weight[None, :, :].repeat(batch_size, 1, 1)],
                dim=1)
            token_augment = torch.cat(
                [token_augment,
                 torch.zeros_like(token_embeddings[:, token_augment.shape[1]:, :])],
                dim=1)

        return token_embeddings, token_augment, token_mask

    # ------------------------------------------------------------------ #
    def forward(self, embeddings: torch.Tensor, keypoints: torch.Tensor,
                condition: torch.Tensor, ray_cond: torch.Tensor,
                bbox_center: torch.Tensor, bbox_scale: torch.Tensor,
                ori_img_size: torch.Tensor, affine_trans: torch.Tensor,
                img_size: torch.Tensor, cam_int: torch.Tensor):
        token_embeddings, token_augment, token_mask = self._build_tokens(
            keypoints, condition)

        image_augment = self._image_augment(embeddings)
        embeddings = self.ray_cond_emb(embeddings, ray_cond)

        # The reference flattens the image embedding once, before the layer
        # loop, and keeps it flat for the whole stack.
        image_embedding = embeddings.flatten(2).permute(0, 2, 1)
        image_augment = image_augment.flatten(2).permute(0, 2, 1)

        tokens = token_embeddings
        for layer in self.decoder.layers:
            tokens, image_embedding = layer(
                tokens, image_embedding, token_augment, image_augment, token_mask)

        tokens = self.decoder.norm_final(tokens)
        pose_token = tokens[:, 0]

        output = self.head_pose(pose_token, None)
        if self.head_camera is not None:
            output["pred_cam"] = self.head_camera(pose_token, None)

        # Camera projection, mirroring the reference IntermPred tail.
        output.update(self._project(output, bbox_center, bbox_scale,
                                    ori_img_size, img_size, cam_int))
        return output, tokens

    # ------------------------------------------------------------------ #
    def _project(self, output, bbox_center, bbox_scale, ori_img_size,
                 img_size, cam_int):
        """Reproduce the reference perspective projection for this branch."""
        points_3d = output["pred_keypoints_3d"]
        pred_cam = output["pred_cam"]
        batch_size = points_3d.shape[0]

        scale_factor = getattr(self.head_camera, "default_scale_factor", 1)
        s = -pred_cam[:, 0]
        tx = pred_cam[:, 1]
        ty = -pred_cam[:, 2]

        bs = bbox_scale[:, 0] * s * scale_factor + 1e-8
        focal_length = cam_int[:, 0, 0]
        tz = 2 * focal_length / bs

        use_intrin_center = self.cfg.MODEL.DECODER.get("USE_INTRIN_CENTER", False)
        if not use_intrin_center:
            cx = 2 * (bbox_center[:, 0] - (ori_img_size[:, 0] / 2)) / bs
            cy = 2 * (bbox_center[:, 1] - (ori_img_size[:, 1] / 2)) / bs
        else:
            cx = 2 * (bbox_center[:, 0] - cam_int[:, 0, 2]) / bs
            cy = 2 * (bbox_center[:, 1] - cam_int[:, 1, 2]) / bs

        pred_cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
        j3d_cam = points_3d + pred_cam_t.unsqueeze(1)

        # ``perspective_projection`` of the reference geometry utils.
        focal_x = cam_int[:, 0, 0].unsqueeze(1)
        focal_y = cam_int[:, 1, 1].unsqueeze(1)
        principal_x = cam_int[:, 0, 2].unsqueeze(1)
        principal_y = cam_int[:, 1, 2].unsqueeze(1)
        u = focal_x * j3d_cam[:, :, 0] / j3d_cam[:, :, 2] + principal_x
        v = focal_y * j3d_cam[:, :, 1] / j3d_cam[:, :, 2] + principal_y

        return {
            "pred_keypoints_2d": torch.stack([u, v], dim=-1).reshape(batch_size, -1, 2),
            "pred_cam_t": pred_cam_t,
            "focal_length": focal_length,
            "pred_keypoints_2d_depth": j3d_cam[:, :, 2],
        }


# --------------------------------------------------------------------------- #
# Unified graph
# --------------------------------------------------------------------------- #
class UnifiedSAMMHRGraph(nn.Module):
    """The single ``sam_mhr`` graph: body branch + hand branch + MHR asset.

    The MHR asset is a *single* submodule shared by the two regression heads
    and by the standalone entry point, so all three call sites are literally
    the same weights - exactly as in the reference model, where both heads load
    the same MHR file.
    """

    def __init__(self, model, exportable_mhr: nn.Module):
        super().__init__()
        self.body_branch = BranchModule(model, BODY, exportable_mhr)
        self.hand_branch = BranchModule(model, HAND, exportable_mhr)
        # Standalone entry point. Sharing the module guarantees that the
        # post-IK re-skin uses exactly the same asset as the heads.
        self.mhr = exportable_mhr
        self.cfg = model.cfg

    def forward(self,
                body_features, body_prompts, body_condition, body_ray,
                body_bbox_center, body_bbox_scale, body_ori_img_size,
                body_affine_trans, body_img_size, body_cam_int,
                hand_features, hand_prompts, hand_condition, hand_ray,
                hand_bbox_center, hand_bbox_scale, hand_ori_img_size,
                hand_affine_trans, hand_img_size, hand_cam_int,
                mhr_shape_params, mhr_model_params, mhr_expr_params):
        body, body_tokens = self.body_branch(
            body_features, body_prompts, body_condition, body_ray,
            body_bbox_center, body_bbox_scale, body_ori_img_size,
            body_affine_trans, body_img_size, body_cam_int)

        hand, hand_tokens = self.hand_branch(
            hand_features, hand_prompts, hand_condition, hand_ray,
            hand_bbox_center, hand_bbox_scale, hand_ori_img_size,
            hand_affine_trans, hand_img_size, hand_cam_int)

        mhr_vertices, mhr_skeleton = self.mhr(
            mhr_shape_params, mhr_model_params, mhr_expr_params)

        outputs: Dict[str, torch.Tensor] = {}
        for prefix, branch, tokens in (("body", body, body_tokens),
                                       ("hand", hand, hand_tokens)):
            for key in BRANCH_OUTPUT_KEYS:
                value = branch.get(key)
                if isinstance(value, torch.Tensor):
                    outputs[f"{prefix}_{key}"] = value
            outputs[f"{prefix}_tokens"] = tokens
        outputs["mhr_vertices"] = mhr_vertices
        outputs["mhr_skeleton"] = mhr_skeleton
        return outputs


# --------------------------------------------------------------------------- #
# Input / output names
# --------------------------------------------------------------------------- #
def branch_input_names(branch: str) -> List[str]:
    """The graph input names of one branch, in the documented order."""
    return [f"{branch}_{field}" for field in
            ("features", "prompts", "condition", "ray") + GEOMETRY_FIELDS]


def mhr_input_names() -> List[str]:
    """The graph input names of the standalone MHR entry point."""
    return ["mhr_shape_params", "mhr_model_params", "mhr_expr_params"]


def all_input_names() -> List[str]:
    return branch_input_names("body") + branch_input_names("hand") + mhr_input_names()


def all_output_names() -> List[str]:
    names = []
    for branch in ("body", "hand"):
        names.append(f"{branch}_tokens")
        names.extend(f"{branch}_{key}" for key in BRANCH_OUTPUT_KEYS)
    names.extend(["mhr_vertices", "mhr_skeleton"])
    return names


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
def build_manifest_entry(name: str, shapes: Dict[str, List[int]],
                         fixed_batch: int, correctives: bool) -> Dict:
    """Build the manifest entry the runtime adapter consumes."""
    return {
        "name": name,
        "kind": "sam_mhr",
        "target": "sam_mhr",
        "inputs": all_input_names(),
        "outputs": all_output_names(),
        "output_keys": {branch: list(BRANCH_OUTPUT_KEYS) for branch in ("body", "hand")},
        "shapes": shapes,
        "max_batch": fixed_batch,
        "fixed_batch": fixed_batch,
        "correctives": correctives,
        "prompt_count": PROMPT_COUNT,
        "geometry_fields": list(GEOMETRY_FIELDS),
        "mhr_inputs": mhr_input_names(),
    }


def write_manifest(directory: Path, entry: Dict, extra: Optional[Dict] = None) -> None:
    """Write ``manifest.json`` next to the exported artifacts."""
    manifest = {"version": 1, "graphs": [entry]}
    if extra:
        manifest.update(extra)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
