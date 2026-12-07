#!/usr/bin/env python3
"""Run the real unified sam_mhr ONNX graph through the runtime adapter.

Validates that the tensors the adapter builds are accepted by the exported
graph and that the outputs are finite and correctly shaped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch

from tools.project.runtime import UnifiedSAMMHR, sam_mhr_manifest


class CpuRunner:
    """Minimal runner that executes the exported ONNX on the CPU."""

    def __init__(self, path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.inputs = [x.name for x in self.session.get_inputs()]
        self.outputs = [x.name for x in self.session.get_outputs()]

    def __call__(self, values):
        arrays = {n: values[n].detach().cpu().numpy() for n in self.inputs}
        results = self.session.run(self.outputs, arrays)
        return tuple(torch.from_numpy(x) for x in results)


class FakeModel:
    def __init__(self, num_person):
        self._batch_size = 1
        self._max_num_person = 3 * num_person
        self.body_batch_idx = list(range(num_person))
        self.hand_batch_idx = list(range(num_person, 3 * num_person))
        self.cfg = type("C", (), {"MODEL": type("M", (), {"DECODER": {"USE_INTRIN_CENTER": True}})()})()

    def _flatten_person(self, x):
        if self._max_num_person:
            shape = x.shape
            x = x.view(self._batch_size * self._max_num_person, *shape[2:])
        return x


def main():
    root = Path(__file__).resolve().parents[3]
    directory = root / "weights/quantized/sam_mhr_fp16"
    entry = sam_mhr_manifest(directory / "sam_mhr.engine")
    data = torch.load(directory / "validation.pt", weights_only=True)
    inputs = data["inputs"]

    runner = CpuRunner(directory / "sam_mhr.onnx")
    unified = UnifiedSAMMHR(entry, runner)

    num_person = 1
    total = 3 * num_person
    ray = inputs["body_ray"]
    hand_ray = inputs["hand_ray"]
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
    # The hand branch has its own crop geometry.  The merged reference batch
    # holds the body crop followed by the left and right hand crops, so the
    # hand rows carry the hand crop's geometry.
    for field in ("bbox_center", "bbox_scale", "affine_trans"):
        batch[field][:, num_person:num_person + 1] = inputs[f"hand_{field}"][:1]
    batch["ray_cond_hand"][num_person:num_person + 1] = hand_ray[:1]

    model = FakeModel(num_person)
    # The backbone embeddings of the body crop and of the hand crop are
    # different; the hand branch consumes the hand crop's embeddings.
    embeddings = torch.zeros(total, 1280, 32, 32)
    embeddings[:1] = inputs["body_features"][:1]
    embeddings[1:2] = inputs["hand_features"][:1]
    model._sam_mhr_full_embeddings = embeddings
    unified.begin(model, batch, inputs["body_features"][:1],
                  inputs["body_prompts"][:1], inputs["body_condition"][:1])

    for branch, rows in (("body", 1), ("hand", 2)):
        result = unified.result(branch)
        assert result["tokens"].shape == (rows, 2, 1024), result["tokens"].shape
        assert result["pred_vertices"].shape == (rows, 18439, 3), result["pred_vertices"].shape
        for key in entry["output_keys"][branch]:
            value = result[key]
            assert np.isfinite(value.numpy()).all(), f"{branch}.{key} is not finite"
        print(f"  {branch}: {len(entry['output_keys'][branch])} finite pose fields, "
              f"tokens {tuple(result['tokens'].shape)}, vertices {tuple(result['pred_vertices'].shape)}")

    # Compare against the recorded reference for the first row.
    recorded = data["outputs"]
    for branch in ("body", "hand"):
        result = unified.result(branch)
        for key in ("pred_vertices", "pred_keypoints_3d", "pred_cam_t"):
            expected = recorded[f"{branch}_{key}"][:1].float()
            got = result[key][:1].float()
            delta = (got - expected).abs().max().item()
            scale = expected.abs().max().item()
            print(f"  {branch}.{key}: max abs delta {delta:.3e} (value scale {scale:.3e})")
            assert delta <= max(1e-3, scale * 1e-2), (branch, key, delta)

    print("OK")


if __name__ == "__main__":
    main()
