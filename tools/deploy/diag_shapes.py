#!/usr/bin/env python3
"""Print the concrete (data, indices, updates, output) shapes of a sample of
ScatterND nodes so the reference construction can be made exact.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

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

    seen = set()
    for i, n in enumerate(scatter):
        d = np.asarray(by[f"zprobe_{i}_d"])
        idx = np.asarray(by[f"zprobe_{i}_i"])
        u = np.asarray(by[f"zprobe_{i}_u"])
        o = np.asarray(by[f"zprobe_{i}_o"])
        sig = (d.shape, idx.shape, u.shape, o.shape)
        if sig in seen:
            continue
        seen.add(sig)
        print(f"{n.name}\n   data={d.shape} idx={idx.shape} upd={u.shape} out={o.shape}")
        if len(seen) > 25:
            break


if __name__ == "__main__":
    main()
