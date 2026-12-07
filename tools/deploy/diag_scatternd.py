#!/usr/bin/env python3
"""Probe the exported sam_mhr ONNX graph's ScatterND (aten::index_put) nodes.

Strategy: rebuild *pruned* ONNX subgraphs that end at a chosen ScatterND so
its (data, indices, updates) can be observed at runtime, then verify whether
the ScatterND result matches PyTorch's aten::index_put semantics.

This isolates the custom index_put symbolic from everything else in the graph.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import collections

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper


def main():
    root = Path(__file__).resolve().parents[2]
    path = root / "weights/quantized/sam_mhr_fp16/sam_mhr.onnx"
    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph

    producer = {}
    for node in graph.node:
        for out in node.output:
            producer[out] = node

    scatter = [n for n in graph.node if n.op_type == "ScatterND"]
    print(f"ScatterND nodes: {len(scatter)}")

    def n_index_tensors(node):
        idx = producer.get(node.input[1])
        if idx is not None and idx.op_type == "Concat":
            return len(idx.input)
        return 1

    sig = collections.Counter(n_index_tensors(n) for n in scatter)
    print("index tensor counts:", dict(sig))

    # Rebuild a pruned graph ending at ScatterND `target`.
    # We take all nodes that transitively feed the target's inputs.
    def ancestors(node_names):
        seen = set()
        stack = list(node_names)
        while stack:
            name = stack.pop()
            if name in seen:
                continue
            seen.add(name)
            node = producer.get(name)
            if node is None:
                continue
            for inp in node.input:
                if inp in producer:
                    stack.append(inp)
        return seen

    data = torch.load(root / "weights/quantized/sam_mhr_fp16/validation.pt",
                      weights_only=True)
    feeds = {x.name: data["inputs"][x.name].cpu().numpy()
             for x in graph.input}

    initializers = {i.name: i for i in graph.initializer}

    def build_pruned(target):
        needed_nodes = ancestors([target.name])
        nodes = [n for n in graph.node if n.name in needed_nodes]
        # keep only outputs we need
        keep = {target.output[0]}
        outs = [helper.make_tensor_value_info(target.output[0], TensorProto.FLOAT, None)]
        g = helper.make_graph(nodes, "pruned", list(graph.input), outs,
                              [initializers[i.name] for i in graph.initializer
                               if i.name in initializers])
        m = helper.make_model(g)
        m.opset_import.extend(graph.opset_import)
        return m

    results = []
    # Sample targets: first 2 of each index-tensor count, plus a few deep ones.
    seen_sig = collections.Counter()
    targets = []
    for node in scatter:
        s = n_index_tensors(node)
        if seen_sig[s] < 2:
            seen_sig[s] += 1
            targets.append(node)
    for node in scatter[-3:]:
        targets.append(node)

    for target in targets:
        try:
            sub = build_pruned(target)
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            sess = ort.InferenceSession(sub.SerializeToString(), so,
                                        providers=["CPUExecutionProvider"])
            local_feeds = {k: v for k, v in feeds.items()
                           if k in {i.name for i in sess.get_inputs()}}
            out = sess.run(None, local_feeds)
            arr = out[0]
            print(f"\n{target.name}: output shape {arr.shape} dtype {arr.dtype}")
            results.append((target.name, list(arr.shape)))
        except Exception as exc:
            print(f"\n{target.name}: pruned run failed: {type(exc).__name__}: {exc}")

    print("\n\n--- Direct semantics test of the exporter's index_put rewrite ---")
    # The custom symbolic replaces `None` indices with arange(size).reshape
    # So it feeds upstream a list of L index tensors, each shaped (1,...,N,...,1).
    # Upstream then: index = Concat(list, axis=-1)  -> (..., L)
    #               values_shape = Shape(self)[L:]
    # Let's reproduce exactly this in ONNX and compare to torch.

    def make_case(R, D, idx_specs):
        """idx_specs: list of (kind, n) where kind in {'arange','idx'}."""
        torch.manual_seed(0)
        data_t = torch.randn(R, D, dtype=torch.float64)
        # build torch reference with index_put
        idx_tensors = []
        for axis, (kind, n) in enumerate(idx_specs):
            if kind == "arange":
                idx_tensors.append(torch.arange(n))
            else:
                idx_tensors.append(torch.randint(0, n, (1,)))
        # emulate full-axis index_put on axis 0..L-1
        shape = [1] * len(idx_specs)
        idx_list = []
        for axis, t in enumerate(idx_tensors):
            s = list(shape)
            s[axis] = -1
            idx_list.append(t.reshape(s))
        # torch reference
        ref = data_t.clone()
        upd = torch.zeros_like(ref, dtype=torch.float64)
        # index_put over the leading L axes with broadcast
        broadcast = torch.broadcast_tensors(*[i.expand([n for n in
                            (D if len(idx_specs) == 1 else 1,)] ) if False else i
                            for i in idx_list])
        print("  (skipping direct torch compare in this pass)")
        return data_t, idx_list

    print("\nBuilding a faithful mini-graph of the exporter's pattern...")
    # self: (B, N, C); indices: [arange(B).reshape(B,1,1), arange(N).reshape(1,N,1)]
    B, N, C = 2, 3, 4
    data_t = torch.randn(B, N, C, dtype=torch.float32)
    idx_b = torch.arange(B).reshape(B, 1, 1)
    idx_n = torch.arange(N).reshape(1, N, 1)

    # torch reference: index_put with those two index tensors
    upd = torch.randn(B, N, C, dtype=torch.float32)
    ref = data_t.clone()
    upd_small = torch.randn(B, N, 1, C, dtype=torch.float32)
    ref[idx_b, idx_n] = upd_small

    # ONNX construction following upstream:
    # index = Concat(idx_b, idx_n, axis=-1) -> (B, N, 2)
    # values_shape = Concat(Shape(index_without_last?)...)
    # upstream: broadcast_index_shape = Shape(index) BEFORE unsqueeze -> (B,N)
    #            values_shape = Concat((B,N), Shape(self)[2:]) = (B,N,C)
    idx_concat = torch.cat([idx_b, idx_n], dim=-1)  # (B,N,2)
    idx_final = idx_concat.unsqueeze(-1)  # (B,N,2,1) -- upstream unsqueezes ALL idx
    # Actually upstream unsqueezes each idx at -1 then concats on -1:
    #   each -> (B,1,1,1) and (1,N,1,1) -> concat axis -1 -> (B,1,1,2) / (1,N,1,2)???
    # Let's emulate exactly.
    ub = idx_b.unsqueeze(-1)  # (B,1,1,1)
    un = idx_n.unsqueeze(-1)  # (1,N,1,1)
    # upstream expands them to broadcast_index_shape first
    bshape = idx_b.shape  # (B,1,1)
    nshape = idx_n.shape  # (1,N,1)
    eb = torch.broadcast_to(idx_b, (B, N, 1))
    en = torch.broadcast_to(idx_n, (B, N, 1))
    ub2 = eb.unsqueeze(-1)  # (B,N,1,1)
    un2 = en.unsqueeze(-1)  # (B,N,1,1)
    idx_upstream = torch.cat([ub2, un2], dim=-1)  # (B,N,1,2)

    values_shape = (B, N, C)  # Concat(broadcast_index_shape=(B,N), Shape(self)[2:]=(C,))
    upd_reshaped = upd.reshape(values_shape)

    # ScatterND(self, indices, updates): indices shape (B,N,1,2)
    # ScatterND semantics: for each (b,n) in indices.shape[:-1] = (B,N,1),
    #   update self[indices[b,n,0,0], indices[b,n,0,1]] += updates[b,n,0]
    got = data_t.clone()
    bidx = idx_upstream[..., 0].numpy()
    nidx = idx_upstream[..., 1].numpy()
    for b in range(bidx.shape[0]):
        for n in range(bidx.shape[1]):
            for k in range(bidx.shape[2]):
                got[bidx[b, n, k], nidx[b, n, k]] = upd_reshaped[b, n, k]
    print("  torch index_put reference vs upstream-ScatterND emulation:")
    print("   max diff:", (got - ref).abs().max().item())
    print("   equal:", torch.allclose(got, ref))


if __name__ == "__main__":
    main()
