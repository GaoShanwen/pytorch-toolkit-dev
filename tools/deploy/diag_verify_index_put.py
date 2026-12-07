#!/usr/bin/env python3
"""Compare the exporter's index_put lowering with torch semantics, robustly.

The upstream opset-11 index_put handles a *single* index tensor correctly, but
for multiple index tensors it does `index = idx0 + idx1` elementwise before
building the ScatterND index. The exporter's rewrite turns the `None` slot
into an explicit `arange(size)` tensor, so every index_put that PyTorch
traced with an implicit leading `:` becomes a 2-or-3-index index_put and is
routed through that multi-index path.

This script quantifies the consequence for the exact patterns used by the
SAM 3D Body heads.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch.onnx import symbolic_helper, symbolic_opset11

CAPTURED = []


def register():
    def index_put(graph, tensor, indices, updates, accumulate=False):
        items = symbolic_helper._unpack_list(indices)
        rank = tensor.type().dim()
        sizes = tensor.type().sizes()
        CAPTURED.append({
            "rank": rank,
            "sizes": list(sizes) if sizes is not None else None,
            "n_indices": len(items),
            "n_none": sum(1 for it in items if symbolic_helper._is_none(it)),
            "accumulate": bool(accumulate),
        })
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

    print("=" * 78)
    print("Part A: which aten::index_put shapes does the real graph produce?")
    print("=" * 78)

    # Reproduce the exact source patterns from mhr_head.py
    class Hands(torch.nn.Module):
        def forward(self, full_pose_params, left_model_params, right_model_params,
                    hand_idx_l, hand_idx_r):
            full_pose_params = full_pose_params.clone()
            full_pose_params[:, hand_idx_l] = left_model_params
            full_pose_params[:, hand_idx_r] = right_model_params
            return full_pose_params

    class Zero(torch.nn.Module):
        def forward(self, x, idx):
            y = x.clone()
            y[:, idx] = 0
            return y

    m = Hands().eval()
    B, P = 2, 207
    fpp = torch.randn(B, P)
    lmp = torch.randn(B, 3)
    rmp = torch.randn(B, 3)
    hil = torch.tensor([100, 101, 102])
    hir = torch.tensor([150, 151, 152])
    with torch.no_grad():
        torch.onnx.export(m, (fpp, lmp, rmp, hil, hir), "/tmp/probe_hands.onnx",
                          input_names=["f", "l", "r", "hl", "hr"],
                          output_names=["y"], opset_version=17, dynamo=False,
                          do_constant_folding=False)
    print(f"index_put calls: {len(CAPTURED)}")
    for c in CAPTURED:
        print("  ", c)

    print()
    print("=" * 78)
    print("Part B: is the lowering semantically correct?")
    print("=" * 78)

    # Build the exact same op and compare torch vs the ONNX graph.
    import onnx
    import onnxruntime as ort

    model = onnx.load("/tmp/probe_hands.onnx")
    g = model.graph
    sc = [n for n in g.node if n.op_type == "ScatterND"]
    print(f"ScatterND nodes: {len(sc)}")
    for n in sc:
        print(f"  {n.name}: data={n.input[0]} idx={n.input[1]} upd={n.input[2]}")

    # Dump the index tensor of the first ScatterND and the ScatterND output.
    byout = {}
    for n in g.node:
        for o in n.output:
            byout[o] = n
    init = {i.name: i for i in g.initializer}
    for n in g.node:
        if n.op_type == "Concat" and n.input and "Unsqueeze" in str(byout.get(
                n.input[0], type("x", (), {"op_type": ""})).op_type):
            pass

    # Materialise every ScatterND index tensor.
    added = []
    for n in sc:
        name = n.input[1] + "_probe"
        # rename: create alias node
        alias = onnx.helper.make_node("Identity", [n.input[1]], [name])
        g.node.append(alias)
        g.output.append(onnx.helper.make_tensor_value_info(
            name, onnx.TensorProto.INT64, None))
        added.append(name)
    m2 = onnx.helper.make_model(g)
    m2.ir_version = 10
    for op in m2.opset_import:
        op.version = 17
    sess = ort.InferenceSession(m2.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    feeds = {"f": fpp.numpy(), "l": lmp.numpy(), "r": rmp.numpy(),
             "hl": hil.numpy(), "hr": hir.numpy()}
    outs = sess.run(None, feeds)
    got = outs[0]
    for k, name in enumerate(added):
        arr = outs[1 + k]
        print(f"\n{name} shape={arr.shape}")
        print(arr)

    ref = fpp.clone()
    ref[:, hil] = lmp
    ref[:, hir] = rmp
    print(f"\nmax abs diff ONNX vs torch: {np.abs(got - ref.numpy()).max():.6e}")
    print(f"allclose: {np.allclose(got, ref.numpy())}")


if __name__ == "__main__":
    main()
