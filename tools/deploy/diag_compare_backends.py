#!/usr/bin/env python3
"""Localise the drift inside the sam_mhr graph.

Compares the recorded torch outputs against:
  * ONNX Runtime CPU  (FP32)   -- isolates the ONNX lowering
  * ONNX Runtime CUDA (FP32)   -- same graph, CUDA kernels
  * TensorRT FP16 engine        -- the deployed engine
  * TensorRT FP32 engine        -- the diagnostic engine

and reports per-output drift for each backend, so we can tell whether the
error comes from the ONNX export, the runtime, or FP16 rounding.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import numpy as np
import torch


def stats(got, exp):
    got = np.asarray(got, dtype=np.float64)
    exp = np.asarray(exp, dtype=np.float64)
    diff = np.abs(got - exp)
    return {
        "max_abs": float(diff.max()),
        "rel_l2": float(np.linalg.norm(got - exp)
                        / max(np.linalg.norm(exp), 1e-8)),
    }


def main():
    root = Path(__file__).resolve().parents[2]
    fp16_dir = root / "weights/quantized/sam_mhr_fp16"
    fp32_dir = root / "weights/quantized/sam_mhr_fp32_diag"

    data = torch.load(fp16_dir / "validation.pt", weights_only=True)
    inputs = data["inputs"]
    expected = data["outputs"]

    results = {}

    # --- ONNX Runtime CPU -------------------------------------------------
    import onnxruntime as ort
    sess = ort.InferenceSession(str(fp16_dir / "sam_mhr.onnx"),
                                providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    feeds = {x.name: inputs[x.name].cpu().numpy() for x in sess.get_inputs()}
    outs = dict(zip(names, sess.run(names, feeds)))
    results["onnx_cpu_fp32"] = {k: stats(v, expected[k]) for k, v in outs.items()}

    # --- ONNX Runtime CUDA ------------------------------------------------
    try:
        import onnxruntime as ort
        csess = ort.InferenceSession(str(fp16_dir / "sam_mhr.onnx"),
                                     providers=["CUDAExecutionProvider"])
        cnames = [o.name for o in csess.get_outputs()]
        cfeeds = {x.name: inputs[x.name].cpu().numpy()
                  for x in csess.get_inputs()}
        couts = dict(zip(cnames, csess.run(cnames, cfeeds)))
        results["onnx_cuda_fp32"] = {k: stats(v, expected[k])
                                     for k, v in couts.items()}
    except Exception as exc:
        print(f"ONNX CUDA EP unavailable: {exc}")

    # --- TensorRT engines -------------------------------------------------
    from tools.project.runtime import GraphRunner
    for tag, directory in (("trt_fp16", fp16_dir), ("trt_fp32", fp32_dir)):
        engine = directory / "sam_mhr.engine"
        if not engine.is_file():
            print(f"{tag}: engine missing, skipped")
            continue
        runner = GraphRunner(engine, "trt")
        vals = runner(inputs)
        got = {}
        for name, value in zip(runner.outputs, vals):
            got[name] = value.detach().cpu().float().numpy()
        results[tag] = {k: stats(v, expected[k]) for k, v in got.items()}

    # --- Report -----------------------------------------------------------
    order = ["onnx_cpu_fp32", "onnx_cuda_fp32", "trt_fp32", "trt_fp16"]
    order = [k for k in order if k in results]
    keys = list(expected)

    header = f"{'output':42s}" + "".join(f"{k:>22s}" for k in order)
    print(header)
    print("-" * len(header))
    rows = []
    for name in keys:
        row = f"{name:42s}"
        vals = []
        for k in order:
            m = results[k].get(name)
            if m is None:
                row += f"{'-':>22s}"
                vals.append(0.0)
            else:
                row += f"{m['rel_l2']:>22.6e}"
                vals.append(m["rel_l2"])
        rows.append((name, vals))
        print(row)

    print("\n\n=== max_abs per output ===")
    header = f"{'output':42s}" + "".join(f"{k:>22s}" for k in order)
    print(header)
    for name in keys:
        row = f"{name:42s}"
        for k in order:
            m = results[k].get(name)
            row += f"{'-':>22s}" if m is None else f"{m['max_abs']:>22.6e}"
        print(row)

    # Worst offenders per backend
    for k in order:
        print(f"\n--- worst 8 by rel_l2: {k} ---")
        items = sorted(((results[k][n]["rel_l2"], results[k][n]["max_abs"], n)
                        for n in keys if n in results[k]), reverse=True)
        for rel, ma, n in items[:8]:
            print(f"  {n:42s} rel_l2={rel:.6e} max_abs={ma:.6e}")

    (root / "output/backend_comparison.json").write_text(json.dumps(results, indent=2))
    print("\nwrote output/backend_comparison.json")


if __name__ == "__main__":
    main()
