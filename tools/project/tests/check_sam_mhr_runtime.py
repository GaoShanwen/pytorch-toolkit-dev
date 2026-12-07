#!/usr/bin/env python3
"""Contract check for the unified sam_mhr runtime adapter.

Runs the exported ONNX through the adapter's pack/unpack path with the
recorded validation tensors and compares against the recorded outputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from tools.project.runtime import UnifiedSAMMHR, sam_mhr_manifest


class FakeRunner:
    """Stands in for GraphRunner: replays the recorded ONNX outputs."""

    def __init__(self, inputs, output_names, recorded):
        self.inputs = list(inputs)
        self.outputs = list(output_names)
        self._recorded = recorded
        self.seen = []

    def __call__(self, values):
        for name in self.inputs:
            assert name in values, f"missing input {name}"
        self.seen.append({k: tuple(v.shape) for k, v in values.items()})
        return tuple(self._recorded[name] for name in self.outputs)


class FakeModel:
    """Minimal stand-in exposing the reference flattening helpers."""

    def __init__(self, batch_size, num_person):
        # The reference merges the body crop and the two hand crops, so the
        # flattened person axis holds 3 * num_person rows.
        self._batch_size = batch_size
        self._max_num_person = 3 * num_person
        self.body_batch_idx = list(range(num_person))
        self.hand_batch_idx = list(range(num_person, 3 * num_person))

        class Cfg:
            MODEL = type("M", (), {"DECODER": {"USE_INTRIN_CENTER": True}})()

        self.cfg = Cfg()

    def _flatten_person(self, x):
        if self._max_num_person:
            shape = x.shape
            x = x.view(self._batch_size * self._max_num_person, *shape[2:])
        return x


def build_batch(inputs, num_person):
    """Rebuild the reference-shaped batch for ``num_person`` persons.

    The merged reference batch holds the body crop followed by the left and
    right hand crops, so the person axis has ``3 * num_person`` rows.
    """
    total = 3 * num_person
    # The recorded validation tensors only hold the three exported rows; the
    # merged reference batch needs one row per crop.
    ray = inputs["body_ray"]
    hand_ray = inputs["hand_ray"]
    if ray.shape[0] < total:
        ray = ray.repeat((total + ray.shape[0] - 1) // ray.shape[0], 1, 1, 1)[:total]
    if hand_ray.shape[0] < total:
        hand_ray = hand_ray.repeat((total + hand_ray.shape[0] - 1) // hand_ray.shape[0], 1, 1, 1)[:total]
    batch = {
        "img": torch.zeros(1, total, 3, 512, 512),
        "bbox_center": inputs["body_bbox_center"][:1].expand(1, total, 2).contiguous(),
        "bbox_scale": inputs["body_bbox_scale"][:1].expand(1, total, 2).contiguous(),
        "ori_img_size": inputs["body_ori_img_size"][:1].expand(1, total, 2).contiguous(),
        "affine_trans": inputs["body_affine_trans"][:1].expand(1, total, 2, 3).contiguous(),
        "img_size": inputs["body_img_size"][:1].expand(1, total, 2).contiguous(),
        "cam_int": inputs["body_cam_int"][0].unsqueeze(0),
        "ray_cond": ray[:total],
        "ray_cond_hand": hand_ray[:total],
    }
    return batch


def main():
    root = Path(__file__).resolve().parents[3]
    directory = root / "weights/quantized/sam_mhr_fp16"
    entry = sam_mhr_manifest(directory / "sam_mhr.engine")
    data = torch.load(directory / "validation.pt", weights_only=True)
    inputs, outputs = data["inputs"], data["outputs"]

    import onnx
    model = onnx.load(directory / "sam_mhr.onnx", load_external_data=False)
    onnx_inputs = [i.name for i in model.graph.input]
    onnx_outputs = [o.name for o in model.graph.output]

    runner = FakeRunner(onnx_inputs, onnx_outputs, outputs)
    unified = UnifiedSAMMHR(entry, runner)

    print("manifest-only inputs:", sorted(set(entry["inputs"]) - set(onnx_inputs)))

    num_person = 1
    batch = build_batch(inputs, num_person)
    stub = FakeModel(1, num_person)

    # The graph always evaluates both branches; the hand branch needs the
    # backbone embeddings of the hand crops.
    stub._sam_mhr_full_embeddings = torch.zeros(3 * num_person, 1280, 32, 32)
    unified.begin(stub, batch, inputs["body_features"][:1],
                  inputs["body_prompts"][:1], inputs["body_condition"][:1])
    body = unified.result("body")
    hand = unified.result("hand")

    for branch, result in (("body", body), ("hand", hand)):
        keys = entry["output_keys"][branch]
        assert set(result) - {"tokens"} == set(keys), (branch, sorted(result))
        # The body branch holds one row per person, the hand branch one row
        # per hand crop.  The exporter replicated its first captured row
        # across the fixed batch, so the recorded output of row zero is the
        # reference for the first row of each branch.
        assert result["pred_pose_raw"].shape[0] == (1 if branch == "body" else 2)
        for key in keys:
            expected = outputs[f"{branch}_{key}"][:1].float()
            got = result[key][:1].float()
            assert got.shape == expected.shape, (branch, key, got.shape, expected.shape)
            delta = (got - expected).abs().max().item()
            assert delta < 1e-4, (branch, key, delta)
        tokens_expected = outputs[f"{branch}_tokens"][:1].float()
        delta = (result["tokens"][:1].float() - tokens_expected).abs().max().item()
        assert delta < 1e-4, (branch, "tokens", delta)
        print(f"  {branch}: {len(keys)} pose fields + tokens match the recorded outputs "
              f"({result['pred_pose_raw'].shape[0]} row(s))")

    # The graph must always be fed the exported fixed batch.
    for shapes in runner.seen:
        for name, shape in shapes.items():
            assert shape[0] == 3, (name, shape)
    print(f"  every graph call used the fixed batch of 3 ({len(runner.seen)} call(s))")

    # A single person must be padded to the fixed batch of three.
    single_batch = build_batch(inputs, 1)
    single = FakeModel(1, 1)
    single._sam_mhr_full_embeddings = torch.zeros(3, 1280, 32, 32)
    unified.begin(single, single_batch, inputs["body_features"][:1],
                  inputs["body_prompts"][:1], inputs["body_condition"][:1])
    result = unified.result("body")
    delta = (result["pred_vertices"].float() - outputs["body_pred_vertices"][:1].float()).abs().max().item()
    print(f"  padded single-person body row matches the recorded row (max delta {delta:.2e})")
    assert delta < 1e-4
    for shapes in runner.seen[-1:]:
        for name, shape in shapes.items():
            assert shape[0] == 3, (name, shape)
    print("  single-person call was padded to the fixed batch of 3")

    # Two persons need two body rows and four hand rows, which no longer fit
    # the exported batch of three; this must be rejected explicitly.
    two = FakeModel(1, 2)
    two._sam_mhr_full_embeddings = torch.zeros(6, 1280, 32, 32)
    try:
        unified.begin(two, build_batch(inputs, 2), inputs["body_features"][:2],
                      inputs["body_prompts"][:2], inputs["body_condition"][:2])
    except ValueError as exc:
        print(f"  over-capacity hand branch rejected: {exc}")
    else:
        raise AssertionError("expected the four-hand-row call to be rejected")

    # A refinement call with four prompts must be rejected, not silently wrong.
    try:
        unified.begin(single, single_batch, inputs["body_features"][:1],
                      inputs["body_prompts"][:1].repeat(1, 4, 1),
                      inputs["body_condition"][:1])
    except ValueError as exc:
        print(f"  refinement prompt count rejected: {exc}")
    else:
        raise AssertionError("expected the four-prompt refinement call to be rejected")

    # The reference clears the hand indices before the refinement pass, so the
    # inactive hand branch must be filled with a valid row.
    refinement = FakeModel(1, 1)
    refinement.hand_batch_idx = []
    refinement._sam_mhr_full_embeddings = torch.zeros(3, 1280, 32, 32)
    unified.begin(refinement, single_batch, inputs["body_features"][:1],
                  inputs["body_prompts"][:1], inputs["body_condition"][:1])
    assert "hand" not in unified._results
    shapes = runner.seen[-1]
    for name, shape in shapes.items():
        assert shape[0] == 3, (name, shape)
    print(f"  inactive hand branch filled with the body row "
          f"({len(shapes)} inputs, all at the fixed batch of 3)")

    print("OK")


if __name__ == "__main__":
    main()
