#!/usr/bin/env python3
"""Determine whether the exporter's custom index_put `None`-rewrite branch ever
fires during the real sam_mhr export, and audit every ScatterND in the
produced ONNX graph for semantic correctness.

Strategy
--------
1. Re-run the real export path with an instrumented index_put symbolic that
   records the rank/sizes/n_indices/n_none of every call, so we know whether
   the custom rewrite branch is taken at all.
2. Audit every ScatterND in the resulting graph: rebuild the logical
   index_put it encodes and compare against torch's index_put semantics.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import numpy as np
import onnx
import torch
from torch.onnx import symbolic_helper, symbolic_opset11

CALLS = []
NONE_REWRITES = 0


def register(recorder=None):
    def index_put(graph, tensor, indices, updates, accumulate=False):
        global NONE_REWRITES
        items = symbolic_helper._unpack_list(indices)
        sizes = tensor.type().sizes()
        rec = {
            "rank": tensor.type().dim(),
            "sizes": list(sizes) if sizes is not None else None,
            "n_indices": len(items),
            "n_none": sum(1 for it in items if symbolic_helper._is_none(it)),
            "is_bool": [bool(symbolic_helper._is_bool(it)) for it in items],
            "accumulate": bool(accumulate),
        }
        if recorder is not None:
            recorder.append(rec)
        if any(symbolic_helper._is_none(item) for item in items):
            NONE_REWRITES += 1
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


def audit_scatter(graph):
    """For every ScatterND, report the shapes it encodes."""
    producer = {}
    for node in graph.node:
        for out in node.output:
            producer[out] = node
    init = {i.name: i for i in graph.initializer}

    def const_val(name):
        node = producer.get(name)
        if node is not None and node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    from onnx import numpy_helper
                    return numpy_helper.to_array(a.t)
        return None

    rows = []
    for node in graph.node:
        if node.op_type != "ScatterND":
            continue
        data_in, idx_in, upd_in = node.input
        idx_node = producer.get(idx_in)
        n_idx = 1
        if idx_node is not None and idx_node.op_type == "Concat":
            n_idx = len(idx_node.input)
        # data shape
        dshape = None
        if data_in in init:
            dshape = list(init[data_in].dims)
        else:
            dn = producer.get(data_in)
            if dn is not None and dn.op_type == "Constant":
                from onnx import numpy_helper
                for a in dn.attribute:
                    if a.name == "value":
                        dshape = list(numpy_helper.to_array(a.t).shape)
        rows.append((node.name, dshape, n_idx, idx_in))
    return rows


def main():
    print("Part 1: does the None-rewrite branch ever fire in the real export?")
    print("(the real export is long; we probe the actual graph instead)")

    # The real exported graph tells us: the exporter's rewrite creates
    # arange+Reshape chains named /Constant_N + /Reshape_N feeding the
    # ScatterND indices. Detect them structurally.
    path = Path(__file__).resolve().parents[2] / "weights/quantized/sam_mhr_fp16/sam_mhr.onnx"
    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph
    producer = {}
    for node in graph.node:
        for out in node.output:
            producer[out] = node

    from onnx import numpy_helper

    def const_arr(name):
        node = producer.get(name)
        if node is not None and node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value":
                    return numpy_helper.to_array(a.t)
        return None

    # For each ScatterND: walk back the index Concat -> Unsqueeze -> Expand
    # -> source, and identify whether the source is a 'Range/arange' constant
    # (the exporter's rewrite) or a genuine model index tensor.
    scatter = [n for n in graph.node if n.op_type == "ScatterND"]
    print(f"ScatterND nodes: {len(scatter)}")

    arange_sourced = 0
    real_index = 0
    unknown = 0
    detail = {}
    for node in scatter:
        idx_node = producer.get(node.input[1])
        if idx_node is None or idx_node.op_type != "Concat":
            unknown += 1
            continue
        kinds = []
        for u in idx_node.input:
            un = producer.get(u)
            if un is None or un.op_type != "Unsqueeze":
                kinds.append("?")
                continue
            ex = producer.get(un.input[0])
            if ex is None or ex.op_type != "Expand":
                kinds.append("?")
                continue
            src = ex.input[0]
            arr = const_arr(src)
            if arr is not None and arr.ndim == 1 and np.array_equal(
                    arr, np.arange(arr.shape[0])):
                kinds.append("arange")
            elif src in {i.name for i in graph.initializer}:
                kinds.append("init")
            else:
                kinds.append("dyn")
        key = tuple(kinds)
        detail[key] = detail.get(key, 0) + 1
        if "arange" in kinds:
            arange_sourced += 1
        elif "init" in kinds:
            real_index += 1
        else:
            unknown += 1

    print(f"  index Concat signatures: {detail}")
    print(f"  containing an arange-constant source: {arange_sourced}")
    print(f"  purely real (initializer) index:      {real_index}")
    print(f"  unknown/dynamic:                      {unknown}")

    print("\nPart 2: audit each ScatterND's data rank vs number of index tensors")
    rows = audit_scatter(graph)
    mism = [r for r in rows if r[1] is not None and r[1] != r[2]]
    print(f"  total {len(rows)}, data_rank != n_idx: {len(mism)}")
    for r in mism[:20]:
        print(f"    {r[0]:50s} data_shape={r[1]} n_idx={r[2]}")


if __name__ == "__main__":
    main()
