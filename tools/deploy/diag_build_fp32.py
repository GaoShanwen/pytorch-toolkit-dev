#!/usr/bin/env python3
"""Build an FP32 TensorRT engine for sam_mhr in a SEPARATE diagnostic folder.

This does NOT overwrite weights/quantized/sam_mhr_fp16. It reuses the same
exported ONNX graph and the same saved inputs, but:
  * builds the engine in FP32 (no BuilderFlag.FP16)
  * disables TF32 for the torch reference comparison
  * writes its own manifest/validation into the diagnostic folder

Usage:
  python tools/deploy/diag_build_fp32.py --out weights/quantized/sam_mhr_fp32_diag
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

# Strict FP32: no TF32 anywhere in torch.
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT", "0")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision("highest")
print("TF32 matmul allowed:", torch.backends.cuda.matmul.allow_tf32)
print("TF32 cudnn allowed:", torch.backends.cudnn.allow_tf32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path,
                   default=Path("weights/quantized/sam_mhr_fp16"))
    p.add_argument("--out", type=Path,
                   default=Path("weights/quantized/sam_mhr_fp32_diag"))
    p.add_argument("--workspace-gb", type=float, default=16)
    p.add_argument("--batch", type=int, default=3)
    args = p.parse_args()

    src = args.src
    out = args.out
    if out.exists():
        print(f"removing stale diagnostic dir {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # Copy the ONNX + manifest + validation inputs; the ONNX is reused as-is.
    shutil.copy2(src / "sam_mhr.onnx", out / "sam_mhr.onnx")
    shutil.copy2(src / "validation.pt", out / "validation.pt")
    manifest = json.loads((src / "manifest.json").read_text())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    import tensorrt as trt
    print(f"TensorRT {trt.__version__}")

    entry = manifest["graphs"][0]
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(
        trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(out / "sam_mhr.onnx")):
        raise RuntimeError("\n".join(str(parser.get_error(i))
                                     for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                                  int(args.workspace_gb * (1 << 30)))
    # NO FP16 flag -> FP32 build.
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shape = list(entry["shapes"][inp.name])
        minimum = optimum = maximum = shape
        profile.set_shape(inp.name, minimum, optimum, maximum)
    config.add_optimization_profile(profile)

    print(f"Building FP32 engine (batch={args.batch}) ...", flush=True)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT FP32 build failed")
    (out / "sam_mhr.engine").write_bytes(bytes(serialized))
    manifest["precision"] = "fp32"
    manifest["tensorrt_version"] = trt.__version__
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out / 'sam_mhr.engine'}", flush=True)

    # ---- Validate: FP32 engine vs saved torch reference -------------------
    from tools.project.runtime import GraphRunner
    runner = GraphRunner(out / "sam_mhr.engine", "trt")
    data = torch.load(out / "validation.pt", weights_only=True)
    results = runner(data["inputs"])
    metrics = {}
    for name, result in zip(runner.outputs, results):
        expected = data["outputs"][name].cuda().float()
        result = result.float()
        if not torch.isfinite(result).all():
            raise RuntimeError(f"Non-finite output: {name}")
        metrics[name] = {
            "max_abs": (result - expected).abs().max().item(),
            "relative_l2": ((result - expected).norm()
                            / expected.norm().clamp_min(1e-8)).item(),
        }
    (out / "validation.json").write_text(json.dumps(metrics, indent=2))
    print("\nFP32 engine vs saved torch reference:")
    for name, m in metrics.items():
        print(f"  {name:42s} max_abs={m['max_abs']:.6e} rel_l2={m['relative_l2']:.6e}")


if __name__ == "__main__":
    main()
