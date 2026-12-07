#!/usr/bin/env python3
"""Decisive test of the exporter's custom `aten::index_put` symbolic.

The exporter rewrites `None` indices into `arange(size)` reshaped to
broadcast along its axis, then delegates to the upstream opset-11 symbolic.
Upstream builds `index = Concat(idx_list, axis=-1)` (each idx unsqueezed at
-1) and `values_shape = Concat(Shape(index), Shape(self)[L:])`.

This script reproduces that pattern in pure ONNX and compares the result
against `torch.Tensor.index_put` with the same logical indices.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper


def build_index_put_graph(data, idx_list, accumulate=False):
    """Replicate the exporter's index_put -> ScatterND lowering.

    idx_list: list of index tensors, each already shaped for broadcasting
              along its own axis, e.g. (B,1,1) for axis 0 and (1,N,1) for axis 1.
    """
    L = len(idx_list)
    R = len(data.shape)
    nodes = []
    inits = []

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    data_name = const("data", data)
    idx_names = []
    for i, t in enumerate(idx_list):
        idx_names.append(const(f"idx{i}", np.asarray(t)))

    # upstream: broadcast_index_shape = Shape(index[0])  (before unsqueeze)
    bshape = helper.make_node("Shape", [idx_names[0]], ["bshape"])
    nodes.append(bshape)

    # upstream multi-index path:
    #   index = idx_list[0]
    #   for ind in idx_list[1:]:
    #       index = add(index, ind)      <-- elementwise ADD, not concat!
    #   broadcast_index_shape = Shape(index)
    #   indices_list = [unsqueeze(expand(ind, broadcast_index_shape), [-1]) ...]
    #   index = Concat(indices_list, axis=-1)
    #
    # NOTE: this is the multi-index path, which ADDS the index tensors
    # elementwise. That is only correct when the index tensors live on
    # *different* axes of a broadcast tensor -- the addition is a hack that
    # works for "one-hot-ish" masks, not for general index tensors.

    # Emulate exactly:
    # index = idx0 + idx1 (elementwise, requires same shape)
    cur = idx_names[0]
    for k in range(1, L):
        out = f"add{k}"
        nodes.append(helper.make_node("Add", [cur, idx_names[k]], [out]))
        cur = out
    bshape2 = helper.make_node("Shape", [cur], ["bshape2"])
    nodes.append(bshape2)

    unsq = []
    for k, nm in enumerate(idx_names):
        exp = f"exp{k}"
        nodes.append(helper.make_node("Expand", [nm, "bshape2"], [exp]))
        us = f"us{k}"
        axes = const(f"axes{k}", np.array([-1], dtype=np.int64))
        nodes.append(helper.make_node("Unsqueeze", [exp, axes], [us]))
        unsq.append(us)
    idx_out = "idx_concat"
    nodes.append(helper.make_node("Concat", unsq, [idx_out], axis=-1))

    # sub_data_shape = Shape(self)[L:]
    self_shape = helper.make_node("Shape", [data_name], ["self_shape"])
    nodes.append(self_shape)
    sl_starts = const("sl_starts", np.array([L], dtype=np.int64))
    sl_ends = const("sl_ends", np.array([sys.maxsize], dtype=np.int64))
    sl_axes = const("sl_axes", np.array([0], dtype=np.int64))
    sub = "sub_shape"
    nodes.append(helper.make_node("Slice", ["self_shape", sl_starts, sl_ends, sl_axes],
                                  [sub]))

    # values_shape = Concat(broadcast_index_shape, sub_data_shape)
    vshape = "vshape"
    nodes.append(helper.make_node("Concat", ["bshape2", sub], [vshape], axis=0))

    # values: reshape the updates to values_shape
    upd = const("updates", np.zeros(1, dtype=np.float32))  # placeholder
    return nodes, inits, idx_out, vshape, data_name


def run_graph(nodes, inits, outputs, feed_inputs):
    graph = helper.make_graph(nodes, "g", [], outputs,
                              [numpy_helper.from_array(a) if hasattr(a, "dtype")
                               else a for a in inits])
    model = helper.make_model(graph)
    model.opset_import[0].version = 17
    sess = ort.InferenceSession(model.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    return sess.run(None, feed_inputs)


def main():
    print("=" * 78)
    print("DECISIVE TEST: exporter's aten::index_put rewrite vs torch.index_put")
    print("=" * 78)

    # Pattern used by the exporter: data (B, N, C); index_put along axis 0
    # with a mask (bool -> NonZero-ish) and axis 1 with an index.
    # The exporter's None-rewrite produces:
    #   axis0: arange(B).reshape(B,1,1)
    #   axis1: arange(N).reshape(1,N,1)
    B, N, C = 2, 3, 4
    data = np.random.RandomState(0).randn(B, N, C).astype(np.float32)

    print(f"\ndata shape {data.shape}")

    # Build upstream-equivalent graph for the 2-index case.
    idx_b = np.arange(B, dtype=np.int64).reshape(B, 1, 1)
    idx_n = np.arange(N, dtype=np.int64).reshape(1, N, 1)

    nodes = []
    inits = [numpy_helper.from_array(data, "data"),
             numpy_helper.from_array(idx_b, "idx0"),
             numpy_helper.from_array(idx_n, "idx1")]

    nodes.append(helper.make_node("Shape", ["idx0"], ["bshape"]))
    nodes.append(helper.make_node("Add", ["idx0", "idx1"], ["cur"]))
    nodes.append(helper.make_node("Shape", ["cur"], ["bshape2"]))
    for k in range(2):
        nodes.append(helper.make_node("Expand", [f"idx{k}", "bshape2"], [f"exp{k}"]))
        inits.append(numpy_helper.from_array(np.array([-1], dtype=np.int64),
                                             f"ax{k}"))
        nodes.append(helper.make_node("Unsqueeze", [f"exp{k}", f"ax{k}"], [f"us{k}"]))
    nodes.append(helper.make_node("Concat", ["us0", "us1"], ["idxc"], axis=-1))
    nodes.append(helper.make_node("Shape", ["data"], ["selfshape"]))
    inits.append(numpy_helper.from_array(np.array([2], dtype=np.int64), "st"))
    inits.append(numpy_helper.from_array(np.array([sys.maxsize], dtype=np.int64), "en"))
    inits.append(numpy_helper.from_array(np.array([0], dtype=np.int64), "ax0"))
    nodes.append(helper.make_node("Slice", ["selfshape", "st", "en", "ax0"], ["sub"]))
    nodes.append(helper.make_node("Concat", ["bshape2", "sub"], ["vshape"], axis=0))

    updates = np.random.RandomState(1).randn(B, N, C).astype(np.float32)
    inits.append(numpy_helper.from_array(updates, "upd"))
    nodes.append(helper.make_node("Reshape", ["upd", "vshape"], ["upd_r"]))
    nodes.append(helper.make_node("ScatterND", ["data", "idxc", "upd_r"], ["out"]))

    graph = helper.make_graph(nodes, "g", [], [helper.make_tensor_value_info(
        "out", TensorProto.FLOAT, None)], inits)
    model = helper.make_model(graph)
    model.opset_import[0].version = 17
    model.ir_version = 10
    sess = ort.InferenceSession(model.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    got = sess.run(None, {})[0]

    # torch reference
    tb = torch.arange(B).reshape(B, 1, 1)
    tn = torch.arange(N).reshape(1, N, 1)
    td = torch.from_numpy(data)
    ref = td.clone()
    ref[tb, tn] = torch.from_numpy(updates).reshape(B, N, C)

    print(f"\nONNX ScatterND result shape {got.shape}")
    print(f"torch reference shape {ref.shape}")
    print(f"max abs diff: {np.abs(got - ref.numpy()).max():.6e}")
    print(f"allclose: {np.allclose(got, ref.numpy())}")
    print("\nGot (rounded):")
    print(np.round(got, 3)[:, :, 0])
    print("Ref (rounded):")
    print(np.round(ref.numpy(), 3)[:, :, 0])

    # ---- Now test the ACTUAL exporter scenario: a bool mask index --------
    print("\n" + "=" * 78)
    print("TEST 2: single bool-mask index (aten::index_put with bool mask)")
    print("=" * 78)
    # torch: data[idx] = values  where idx is a bool mask -> masked_scatter
    X, Y = 3, 4
    d2 = np.random.RandomState(2).randn(X, Y).astype(np.float32)
    mask = np.zeros((X, Y), dtype=bool)
    mask[1, 2] = True
    vals = np.array([9.0], dtype=np.float32)
    t = torch.from_numpy(d2)
    r2 = t.clone()
    r2[torch.from_numpy(mask)] = torch.from_numpy(vals)
    print("torch masked result:\n", np.round(r2.numpy(), 3))

    # upstream index_put for a single bool index with values rank>0:
    #   masked_scatter(self, bool_inp, values)
    # masked_scatter ONNX impl (opset11) = ScatterND with NonZero indices.
    nz = np.stack(np.nonzero(mask), axis=1).astype(np.int64)
    print("NonZero indices:", nz.tolist())
    sc = helper.make_node("ScatterND", ["d2", "nz", "vals"], ["out2"])
    g2 = helper.make_graph([sc], "g2", [], [helper.make_tensor_value_info(
        "out2", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(d2, "d2"),
         numpy_helper.from_array(nz, "nz"),
         numpy_helper.from_array(vals, "vals")])
    m2 = helper.make_model(g2)
    m2.opset_import[0].version = 17
    m2.ir_version = 10
    s2 = ort.InferenceSession(m2.SerializeToString(),
                              providers=["CPUExecutionProvider"])
    got2 = s2.run(None, {})[0]
    print("onnx ScatterND result:\n", np.round(got2, 3))
    print("max abs diff vs torch:", np.abs(got2 - r2.numpy()).max())


if __name__ == "__main__":
    main()
