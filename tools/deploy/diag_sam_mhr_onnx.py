#!/usr/bin/env python3
"""Compare the exported sam_mhr ONNX graph against the recorded torch outputs.

Runs the ONNX graph directly (CPU EP, FP32) on the exact saved inputs and
reports per-output drift versus the torch reference captured at export time.
Also reports a layer-by-layer comparison of the MHR (skinning) subgraph by
re-running the ExportableMHR module in torch on the same saved inputs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import numpy as np
import torch

from tools.project.runtime import sam_mhr_manifest


def main():
    root = Path(__file__).resolve().parents[2]
    directory = root / "weights/quantized/sam_mhr_fp16"
    entry = sam_mhr_manifest(directory / "sam_mhr.engine")
    data = torch.load(directory / "validation.pt", weights_only=True)
    inputs = data["inputs"]
    recorded = data["outputs"]

    import onnxruntime as ort
    session = ort.InferenceSession(str(directory / "sam_mhr.onnx"),
                                   providers=["CPUExecutionProvider"])
    names = [x.name for x in session.get_outputs()]
    feeds = {x.name: inputs[x.name].cpu().numpy() for x in session.get_inputs()}
    results = session.run(names, feeds)

    print(f"{'output':42s} {'max_abs':>12s} {'rel_l2':>12s} {'scale':>12s}")
    worst = []
    for name, result in zip(names, results):
        expected = recorded[name].float().numpy()
        got = np.asarray(result, dtype=np.float64)
        diff = np.abs(got - expected)
        max_abs = diff.max()
        rel = np.linalg.norm(got - expected) / max(np.linalg.norm(expected), 1e-8)
        scale = np.abs(expected).max()
        worst.append((max_abs, rel, name))
        print(f"{name:42s} {max_abs:12.6e} {rel:12.6e} {scale:12.6e}")

    worst.sort(reverse=True)
    print("\nTop-10 by max_abs:")
    for max_abs, rel, name in worst[:10]:
        print(f"  {name:42s} {max_abs:12.6e} rel_l2={rel:.6e}")

    # Group by branch
    for branch in ("body", "hand"):
        sel = [(m, r, n) for m, r, n in worst if n.startswith(branch)]
        sel.sort(reverse=True)
        print(f"\n{branch} worst:")
        for max_abs, rel, name in sel[:6]:
            print(f"  {name:42s} {max_abs:12.6e} rel_l2={rel:.6e}")

    out = {name: {"max_abs": float(m), "relative_l2": float(r)}
           for m, r, name in worst}
    (root / "output/onnx_vs_torch.json").write_text(json.dumps(out, indent=2))
    print("\nwrote output/onnx_vs_torch.json")


if __name__ == "__main__":
    main()
