#!/usr/bin/env python3
"""Export DINOv3 + SAM body/hand decoder layers + MHR to ONNX / TensorRT."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.project.utils import add_model_arguments, read_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Image/intrinsics are needed only by the export step, not engine rebuilding.
    add_model_arguments(parser, export=True)
    parser.add_argument("--export-onnx", "--export_onnx", action="store_true")
    parser.add_argument("--convert-trt", "--convert_trt", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--components", nargs="+", choices=("dinov3", "sam", "mhr"), default=["dinov3"], help="Default: DINOv3 backbone only")
    parser.add_argument("--output", type=Path, default=Path("output/body_export"))
    parser.add_argument("--batch", "--max-batch", dest="batch", type=int, default=3, help="Fixed engine batch for all components")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--workspace-gb", type=float, default=4)
    parser.add_argument("--no-correctives", action="store_true", help="Disable MHR pose correctives (changes mesh accuracy)")
    args = parser.parse_args()
    if not (args.all or args.export_onnx or args.convert_trt):
        parser.error("Select --export-onnx, --convert-trt or --all")
    if args.batch < 1 or args.workspace_gb <= 0:
        parser.error("Batch and workspace must be positive")
    from tools.project.runtime import configure_model_environment, load_model
    configure_model_environment()
    from tools.deploy.export import export_components, build_engines
    if args.all or args.export_onnx:
        if args.image is None or args.intrinsics is None:
            parser.error("ONNX export requires --image and --intrinsics FX FY CX CY")
        image, boxes, intrinsics = read_inputs(args)
        model, cfg = load_model(args.checkpoint, args.mhr)
        export_components(model, cfg, image, boxes, intrinsics, args.output,
                          args.components, args.batch, not args.no_correctives)
        del model
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    if args.all or args.convert_trt:
        build_engines(args.output, args.precision, args.workspace_gb, args.batch)


if __name__ == "__main__":
    main()
