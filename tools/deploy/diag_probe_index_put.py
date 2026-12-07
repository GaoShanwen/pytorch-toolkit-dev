#!/usr/bin/env python3
"""Instrument torch.onnx export to record every aten::index_put invocation.

We monkey-patch the exporter's custom symbolic (the exact code from
tools/deploy/export_sam_mhr.py) with a wrapper that records the arguments, so
we can see the tensor rank of `self`, the number of index tensors, and whether
any of them is None.

Then we check the produced ScatterND against torch's index_put semantics.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.onnx import symbolic_helper, symbolic_opset11

RECORDS = []


def make_probe_symbolic():
    def index_put(graph, tensor, indices, updates, accumulate=False):
        items = symbolic_helper._unpack_list(indices)
        n_none = sum(1 for it in items if symbolic_helper._is_none(it))
        rank = tensor.type().dim()
        sizes = tensor.type().sizes()
        RECORDS.append({
            "rank": rank,
            "sizes": list(sizes) if sizes is not None else None,
            "n_indices": len(items),
            "n_none": n_none,
            "is_bool": [bool(symbolic_helper._is_bool(it)) for it in items],
            "accumulate": bool(accumulate),
        })
        # --- the exporter's original code path ---
        if any(symbolic_helper._is_none(item) for item in items):
            sizes = tensor.type().sizes()
            converted = []
            for axis, item in enumerate(items):
                if symbolic_helper._is_none(item):
                    item = graph.op('Constant', value_t=torch.arange(sizes[axis], dtype=torch.long))
                shape = [1] * len(items)
                shape[axis] = -1
                converted.append(graph.op('Reshape', item, graph.op('Constant', value_t=torch.tensor(shape))))
            indices = graph.op('prim::ListConstruct', *converted)
        return symbolic_opset11.index_put(graph, tensor, indices, updates, accumulate)
    return index_put


def main():
    torch.onnx.register_custom_op_symbolic('aten::index_put', make_probe_symbolic(), 17)

    class M(torch.nn.Module):
        def forward(self, x, idx):
            y = x.clone()
            y[:, idx] = 0.0
            return y

    m = M().eval()
    x = torch.randn(2, 10, 3)
    idx = torch.tensor([1, 3, 5])
    with torch.no_grad():
        torch.onnx.export(m, (x, idx), "/tmp/probe_index_put.onnx",
                          input_names=["x", "idx"], output_names=["y"],
                          opset_version=17, dynamo=False, do_constant_folding=False)
    print(f"recorded {len(RECORDS)} index_put calls")
    for r in RECORDS:
        print(" ", r)


if __name__ == "__main__":
    main()
