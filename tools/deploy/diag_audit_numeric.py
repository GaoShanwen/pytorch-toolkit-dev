#!/usr/bin/env python3
"""Definitive audit: does each ScatterND in the sam_mhr ONNX graph implement
the same result as PyTorch's aten::index_put produced at export time?

We reconstruct torch's index_put semantics from the *information the ONNX
graph carries*:

  * `data` has shape (..., D_k, ..., trailing)
  * `indices` has shape (..., K) where K = number of indexed axes
  * `updates` has shape (..., trailing)  (broadcast over the index block)

torch's index_put with K index tensors indexes the FIRST K axes of `data`.
The upstream ONNX lowering builds a *flat* index by summing one-hot style
index columns, which only coincides with torch's semantics when each column
is a one-hot indicator of one axis.

We therefore check the concrete condition: for the lowering to be equivalent,
the ScatterND index tensor must satisfy, for every row, the relation

    index_flat = sum_j idx[..., j] * stride_j      (stride over data's first K axes)

with each column contributing to a *distinct* axis. We verify numerically by
building the reference from the ScatterND's own index tensor under torch's
"each column = an axis index" interpretation and under the "sum" interpretation,
and report which one matches the graph output.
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

    g = onnx.GraphProto()
    g.CopyFrom(graph)
    wanted = []
    for i, n in enumerate(scatter):
        for tag, src in (("d", n.input[0]), ("i", n.input[1]), ("u", n.input[2]),
                         ("o", n.output[0])):
            nm = f"zprobe_{i}_{tag}"
            g.node.append(onnx.helper.make_node("Identity", [src], [nm]))
            wanted.append((i, tag, nm))
            elem = onnx.TensorProto.INT64 if tag == "i" else onnx.TensorProto.FLOAT
            g.output.append(onnx.helper.make_tensor_value_info(nm, elem, None))

    m2 = onnx.helper.make_model(g)
    m2.ir_version = 10
    for op in m2.opset_import:
        op.version = 17
    sess = ort.InferenceSession(m2.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    data = torch.load(root / "weights/quantized/sam_mhr_fp16/validation.pt",
                      weights_only=True)
    feeds = {x.name: data["inputs"][x.name].cpu().numpy()
             for x in sess.get_inputs()}
    outs = sess.run(out_names, feeds)
    by = dict(zip(out_names, outs))

    results = collections.Counter()
    details = []
    for i, n in enumerate(scatter):
        d = np.asarray(by[f"zprobe_{i}_d"])
        idx = np.asarray(by[f"zprobe_{i}_i"])
        u = np.asarray(by[f"zprobe_{i}_u"])
        o = np.asarray(by[f"zprobe_{i}_o"])

        # --- ONNX ScatterND reference (exact spec) ------------------------
        # indices shape (..., K); for each leading index tuple we write
        # data[idx_0, ..., idx_{K-1}] = updates
        k = idx.shape[-1]
        lead = idx.shape[:-1]
        trailing = d.shape[k:]
        block = int(np.prod(trailing)) if trailing else 1

        ref_onnx = d.copy()
        flat_idx = idx.reshape(-1, k)
        uu = u.reshape(-1, block) if u.size % block == 0 else u.reshape(-1, 1)
        n_rows = flat_idx.shape[0]
        rows_u = uu.reshape(n_rows, -1) if uu.shape[0] == n_rows else None
        ok_onnx = True
        for r in range(n_rows):
            pos = tuple(int(flat_idx[r, j]) for j in range(k))
            if any(p >= d.shape[j] for j, p in enumerate(pos)):
                ok_onnx = False
                break
            ref_onnx[pos] = rows_u[r]
        d_onnx = float(np.abs(o - ref_onnx).max()) if ok_onnx else float("inf")

        # --- torch index_put reference (each column = one axis) -----------
        # torch: data[idx0, idx1, ..., idx_{K-1}] = updates
        # torch broadcasts the K index tensors together; the result has the
        # broadcast leading shape, and `updates` must broadcast to
        # broadcast_shape + trailing.
        # The ONNX index tensor's leading shape is (lead) with a possible
        # extra broadcast dim. We try to interpret column j as the index
        # into axis j.
        d_torch = None
        try:
            tidx = torch.from_numpy(idx.astype(np.int64))
            cols = [tidx[..., j] for j in range(k)]
            bshape = torch.broadcast_shapes(*[tuple(c.shape) for c in cols])
            # ONNX 'lead' has an extra dim compared to torch's broadcast
            # shape in the cases where the exporter added an arange axis.
            # Try both interpretations.
            for cand_lead in (bshape, lead):
                if int(np.prod(cand_lead)) != int(np.prod(lead)):
                    continue
                tu = torch.from_numpy(u.reshape(-1))
                if tu.numel() != int(np.prod(cand_lead)) * block:
                    continue
                tu = tu.reshape(cand_lead + trailing)
                ref_t = torch.from_numpy(d).clone()
                ref_t[tuple(cols)] = tu
                diff = float(np.abs(o - ref_t.numpy()).max())
                if d_torch is None or diff < d_torch:
                    d_torch = diff
        except Exception:
            d_torch = None

        tag = "unknown"
        if d_onnx <= 1e-4:
            tag = "matches_onnx_scatternd"
        details.append((n.name, d.shape, idx.shape, u.shape, d_onnx, d_torch, tag))
        results[tag] += 1

    print(f"\naudited {len(details)} ScatterND")
    for kk, v in results.most_common():
        print(f"  {kk}: {v}")

    print("\nper-node (first 25):")
    for name, ds, is_, us, do, dt, tag in details[:25]:
        print(f"  {name:46s} d={str(ds):16s} i={str(is_):18s} "
              f"onnx_diff={do:.2e} torch_diff="
              f"{'n/a' if dt is None else format(dt, '.2e')}")

    bad = [d for d in details if d[4] > 1e-4]
    print(f"\nScatterND NOT matching the ONNX ScatterND spec: {len(bad)}")
    for b in bad[:10]:
        print("  ", b)

    # torch_diff summary
    tds = [d[5] for d in details if d[5] is not None]
    if tds:
        tds = np.array(tds)
        print(f"\ntorch index_put interpretation: n={len(tds)} "
              f"max={tds.max():.3e} median={np.median(tds):.3e} "
              f"frac>1e-4={float((tds > 1e-4).mean()):.3f}")


if __name__ == "__main__":
    main()
