#!/usr/bin/env python3
"""Extract concrete index tensors of every ScatterND in the real sam_mhr graph.

Runs the full graph once, requesting the ScatterND `indices` tensors directly
as session outputs (ORT can return any intermediate tensor by name).

Then classifies each index tensor:
  * "arange-broadcast" pattern: column j is a repeated 0..N-1 ramp, i.e. the
    exporter's None-rewrite.
  * "real index": arbitrary integer indices.
and checks whether the upstream `Add`-based multi-index lowering is valid.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import collections

import numpy as np
import onnx
import onnxruntime as ort
import torch


def main():
    root = Path(__file__).resolve().parents[2]
    path = root / "weights/quantized/sam_mhr_fp16/sam_mhr.onnx"
    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph

    scatter = [n for n in graph.node if n.op_type == "ScatterND"]
    print(f"ScatterND nodes: {len(scatter)}")

    # Request the indices tensors directly as outputs of the same session.
    idx_names = []
    for i, n in enumerate(scatter):
        idx_names.append(n.input[1])

    # Build a copy of the model with those tensors added as outputs.
    g = onnx.GraphProto()
    g.CopyFrom(graph)
    shape_map = {}
    for v in graph.value_info:
        shape_map[v.name] = v
    for v in graph.output:
        shape_map[v.name] = v
    for nm in idx_names:
        if nm in shape_map:
            g.output.append(shape_map[nm])
        else:
            g.output.append(onnx.helper.make_tensor_value_info(
                nm, onnx.TensorProto.INT64, None))
    m2 = onnx.helper.make_model(g)
    m2.ir_version = 10
    for op in m2.opset_import:
        op.version = 17
    sess = ort.InferenceSession(m2.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    print(f"session outputs: {len(out_names)}")

    data = torch.load(root / "weights/quantized/sam_mhr_fp16/validation.pt",
                      weights_only=True)
    feeds = {x.name: data["inputs"][x.name].cpu().numpy()
             for x in sess.get_inputs()}
    outs = sess.run(out_names, feeds)
    by_name = dict(zip(out_names, outs))
    print("ran")

    # Classify
    kinds = collections.Counter()
    ramp_info = collections.Counter()
    per_node = {}
    for i, n in enumerate(scatter):
        nm = n.input[1]
        arr = by_name.get(nm)
        if arr is None:
            kinds["missing"] += 1
            continue
        arr = np.asarray(arr)
        per_node[n.name] = arr
        if arr.ndim == 1:
            kinds["1d"] += 1
            continue
        k = arr.shape[-1]
        # A column is a "ramp" if it equals arange(repeated) broadcast.
        cols = []
        for j in range(k):
            col = arr[..., j]
            ramp = False
            # check if col can be written as base + c*arange(n) pattern
            # simpler: check if the set of unique values is contiguous 0..m-1
            u = np.unique(col)
            if len(u) > 1 and np.array_equal(u, np.arange(u.min(), u.min() + len(u))):
                ramp = True
            cols.append(ramp)
        kinds[f"k={k} rampcols={sum(cols)}"] += 1
        ramp_info[tuple(cols)] += 1

    print("\nkind counts:")
    for kk, v in kinds.most_common():
        print(f"  {kk:24s} {v}")
    print("\nramp-column signatures:")
    for kk, v in ramp_info.most_common():
        print(f"  {kk} -> {v}")

    np.savez_compressed(root / "output/scatter_indices.npz", **per_node)
    print(f"\nsaved {len(per_node)} index tensors")

    # ---- Show representative examples of each signature -----------------
    shown = set()
    for name, arr in per_node.items():
        if arr.ndim < 2:
            continue
        k = arr.shape[-1]
        cols = []
        for j in range(k):
            col = arr[..., j]
            u = np.unique(col)
            ramp = len(u) > 1 and np.array_equal(
                u, np.arange(u.min(), u.min() + len(u)))
            cols.append(ramp)
        sig = (k, tuple(cols))
        if sig in shown:
            continue
        shown.add(sig)
        print(f"\n=== {name}  shape={arr.shape} sig={sig}")
        print(np.array2string(arr.reshape(-1, k)[:8], threshold=60))


if __name__ == "__main__":
    main()
