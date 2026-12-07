#!/usr/bin/env python3
"""Test the exporter's `None`-rewrite branch of aten::index_put.

The rewrite replaces a `None` index slot with `arange(size)` reshaped to
broadcast along that axis, then delegates to the upstream opset-11 symbolic.

For a *single* index tensor the upstream symbolic takes the "one index" path
(unsqueeze + ScatterND) and the rewrite is harmless. For *multiple* index
tensors the upstream symbolic takes the "multi index" path which ADDS the
index tensors elementwise -- that is only valid when the index tensors are
mutually broadcastable one-hot style tensors.

This script constructs the exact lowering for a 2-index index_put where the
second slot came from a `None` rewrite, and compares with torch.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch.onnx import symbolic_helper, symbolic_opset11


def build_symbolic(counter):
    def index_put(graph, tensor, indices, updates, accumulate=False):
        items = symbolic_helper._unpack_list(indices)
        fired = any(symbolic_helper._is_none(item) for item in items)
        counter.append({"fired": fired, "n_items": len(items)})
        if fired:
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
    return index_put


def run_case(name, module, args, counter):
    import onnx
    import onnxruntime as ort

    counter.clear()
    with torch.no_grad():
        ref = module(*args)
        torch.onnx.export(module, args, "/tmp/case.onnx",
                          input_names=[f"i{k}" for k in range(len(args))],
                          output_names=["y"], opset_version=17, dynamo=False,
                          do_constant_folding=False)
    model = onnx.load("/tmp/case.onnx")
    g = model.graph
    sc = [n for n in g.node if n.op_type == "ScatterND"]
    print(f"\n--- {name} ---")
    print(f"  index_put fired-None-rewrite: {counter}")
    print(f"  ScatterND count: {len(sc)}")
    if not sc:
        print("  (no ScatterND)")
        return
    # expose index tensors
    for n in sc:
        nm = n.input[1] + "_p"
        g.node.append(onnx.helper.make_node("Identity", [n.input[1]], [nm]))
        g.output.append(onnx.helper.make_tensor_value_info(
            nm, onnx.TensorProto.INT64, None))
    m2 = onnx.helper.make_model(g)
    m2.ir_version = 10
    for op in m2.opset_import:
        op.version = 17
    sess = ort.InferenceSession(m2.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    feeds = {f"i{k}": (a.numpy() if torch.is_tensor(a) else a)
             for k, a in enumerate(args)}
    try:
        outs = sess.run(None, feeds)
    except Exception as exc:
        print(f"  ORT FAILED: {type(exc).__name__}: {str(exc)[:300]}")
        return
    got = outs[0]
    print(f"  index tensor shape: {outs[1].shape}")
    print(f"  index tensor[0]: {outs[1][0].tolist()}")
    print(f"  max abs diff ONNX vs torch: {np.abs(got - ref.numpy()).max():.6e}")
    print(f"  allclose: {np.allclose(got, ref.numpy())}")
    if not np.allclose(got, ref.numpy()):
        print(f"  torch ref[0][:6]: {ref.numpy()[0][:6].ravel()}")
        print(f"  onnx  got[0][:6]: {got[0][:6].ravel()}")


def main():
    counter = []
    torch.onnx.register_custom_op_symbolic('aten::index_put',
                                           build_symbolic(counter), 17)

    # ---- Case 1: y[:, idx] = vals  (single real index, traced with `:`) ----
    class C1(torch.nn.Module):
        def forward(self, x, idx, vals):
            y = x.clone()
            y[:, idx] = vals
            return y
    run_case("C1: y[:, idx] = vals (B=2,N=8,C=3)",
             C1().eval(),
             (torch.randn(2, 8, 3), torch.tensor([1, 3, 5]), torch.randn(3, 3)),
             counter)

    # ---- Case 2: y[idx, :] = vals -> index on axis 0 -------------------
    class C2(torch.nn.Module):
        def forward(self, x, idx, vals):
            y = x.clone()
            y[idx] = vals
            return y
    run_case("C2: y[idx] = vals (B=4,N=8,C=3), idx on axis0",
             C2().eval(),
             (torch.randn(4, 8, 3), torch.tensor([0, 2]), torch.randn(2, 8, 3)),
             counter)

    # ---- Case 3: y[:, idx] = 0 with idx a *mask-derived* index ---------
    class C3(torch.nn.Module):
        def forward(self, x, idx):
            y = x.clone()
            y[:, idx] = 0
            return y
    run_case("C3: y[:, idx] = 0",
             C3().eval(),
             (torch.randn(2, 8, 3), torch.tensor([1, 3, 5, 7])),
             counter)

    # ---- Case 4: TWO advanced index tensors -> multi-index upstream path
    class C4(torch.nn.Module):
        def forward(self, x, i0, i1):
            y = x.clone()
            y[i0, i1] = 0
            return y
    run_case("C4: y[i0, i1] = 0  (2 advanced indices)",
             C4().eval(),
             (torch.randn(4, 8), torch.tensor([0, 2]), torch.tensor([1, 3])),
             counter)

    # ---- Case 5: 3 advanced index tensors -----------------------------
    class C5(torch.nn.Module):
        def forward(self, x, i0, i1, i2):
            y = x.clone()
            y[i0, i1, i2] = 0
            return y
    run_case("C5: y[i0, i1, i2] = 0  (3 advanced indices)",
             C5().eval(),
             (torch.randn(4, 8, 3), torch.tensor([0, 2]), torch.tensor([1, 3]),
              torch.tensor([0, 2])),
             counter)


if __name__ == "__main__":
    main()
