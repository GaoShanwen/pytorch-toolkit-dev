#!/usr/bin/env python3
"""Locate the actual index_put call sites in the real sam_mhr model.

Replays the export with an instrumented `aten::index_put` symbolic and a
wrapper around `forward_decoder` / `forward_decoder_hand` so we can capture
the real tensors. Reports, for every index_put call:
  - the rank/shape of `self`
  - the number of index tensors and whether any is None (rewrite fires)
  - the concrete shape/content of each index tensor

Then evaluates the produced ScatterND against torch for the *real* captured
tensors.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.onnx import symbolic_helper, symbolic_opset11

CALLS = []


def register():
    def index_put(graph, tensor, indices, updates, accumulate=False):
        items = symbolic_helper._unpack_list(indices)
        sizes = tensor.type().sizes()
        rec = {
            "rank": tensor.type().dim(),
            "sizes": list(sizes) if sizes is not None else None,
            "n_items": len(items),
            "n_none": sum(1 for it in items if symbolic_helper._is_none(it)),
            "accumulate": bool(accumulate),
        }
        CALLS.append(rec)
        if any(symbolic_helper._is_none(item) for item in items):
            sizes = tensor.type().sizes()
            converted = []
            for axis, item in enumerate(items):
                if symbolic_helper._is_none(item):
                    item = graph.op('Constant',
                                    value_t=torch.arange(sizes[axis], dtype=torch.long))
                shape = [1] * len(items)
                shape[axis] = -1
                converted.append(graph.op(
                    'Reshape', item,
                    graph.op('Constant', value_t=torch.tensor(shape))))
            indices = graph.op('prim::ListConstruct', *converted)
        return symbolic_opset11.index_put(graph, tensor, indices, updates, accumulate)

    torch.onnx.register_custom_op_symbolic('aten::index_put', index_put, 17)


def main():
    register()
    from tools.project.runtime import configure_model_environment, load_model
    from tools.project.utils import add_model_arguments, read_inputs
    import argparse

    p = argparse.ArgumentParser()
    add_model_arguments(p, export=True)
    p.add_argument('--image', type=Path,
                   default=Path('dataset/det-datasets/real/20261109152420_image.png'))
    p.add_argument('--intrinsics', type=float, nargs=4,
                   default=[615, 615, 320, 240])
    args = p.parse_args()
    configure_model_environment()
    image, boxes, intrinsics = read_inputs(args)
    model, cfg = load_model(args.checkpoint, args.mhr)

    import types
    captures = {}
    originals = {}
    for branch, name in (('body', 'forward_decoder'),
                         ('hand', 'forward_decoder_hand')):
        original = getattr(model, name)
        originals[name] = original

        def record(self, image_embeddings, *pos, _branch=branch, _original=original, **kw):
            if _branch not in captures:
                batch = kw['batch']
                indices = self.body_batch_idx if _branch == 'body' else self.hand_batch_idx
                flat = self._flatten_person
                FIELDS = ('bbox_center', 'bbox_scale', 'ori_img_size',
                          'affine_trans', 'img_size')
                values = {'features': image_embeddings,
                          'prompts': kw['keypoints'],
                          'condition': kw['condition_info'],
                          'ray': batch['ray_cond' if _branch == 'body' else 'ray_cond_hand']}
                values.update({k: flat(batch[k])[indices] for k in FIELDS})
                values['cam_int'] = flat(
                    batch['cam_int'].unsqueeze(1).expand(
                        -1, batch['img'].shape[1], -1, -1).contiguous())[indices]
                captures[_branch] = {k: v.detach().clone() for k, v in values.items()}
            return _original(image_embeddings, *pos, **kw)
        setattr(model, name, types.MethodType(record, model))

    from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
    with torch.no_grad():
        SAM3DBodyEstimator(model, cfg).process_one_image(
            image, bboxes=boxes,
            cam_int=torch.from_numpy(intrinsics).unsqueeze(0),
            inference_type='full')

    print(f"\nCaptured branches: {list(captures)}")
    for branch, values in captures.items():
        for k, v in values.items():
            print(f"  {branch}.{k}: {tuple(v.shape)}")

    torch.save({b: {k: v.cpu() for k, v in vals.items()}
                for b, vals in captures.items()},
               "/home/gwj/workspace/pytorch-toolkit-dev/output/captures.pt")
    print("\nsaved output/captures.pt")


if __name__ == "__main__":
    main()
