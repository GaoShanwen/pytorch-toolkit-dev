#!/usr/bin/env python3
"""Capture real backbone/decoder tensors from prepared calibration images.

Uses the floating-point reference model and its exact crop/normalization logic.
One NPZ per invocation stores all tensor inputs to a selected graph. These are
calibration inputs, not INT8 graphs. Raw camera frames are retained for YOLO.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "tools/project/config.yaml")
    parser.add_argument("--output", type=Path, required=True, help="New directory; tensors can use substantial disk space")
    parser.add_argument("--components", nargs="+", choices=("dinov3", "sam"), default=["dinov3"])
    parser.add_argument("--limit", type=int, default=100, help="Number of source images; select an entire stratified manifest when possible")
    parser.add_argument("--default-fov", action="store_true", help="Use upstream default FOV for COCO images with unknown intrinsics")
    args = parser.parse_args()
    if args.output.exists() or args.limit < 1:
        parser.error("Use a new output directory and positive --limit")
    import cv2
    import numpy as np
    import torch
    from tools.project.utils import load_inference_config, read_inputs
    from tools.project.runtime import configure_model_environment, load_model
    config = load_inference_config(args.config)
    records = json.loads(args.manifest.read_text())
    if not records:
        parser.error("Manifest is empty")
    # Shuffle before truncation because preparation manifests are scene-ordered.
    import random
    random.Random(42).shuffle(records)
    records = records[:args.limit]
    configure_model_environment()
    model, cfg = load_model(config["checkpoint"], config["mhr"])
    from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
    estimator = SAM3DBodyEstimator(model, cfg)
    args.output.mkdir(parents=True)
    handles, saved = [], []
    current = {}
    targets = []
    if "dinov3" in args.components:
        targets.append(("backbone", model.backbone))
    if "sam" in args.components:
        for branch in ("decoder", "decoder_hand"):
            targets.extend((f"{branch}.layers.{i}", layer) for i, layer in enumerate(getattr(model, branch).layers))

    def hook(name):
        def capture(module, positional, keyword):
            names = ("input",) if name == "backbone" else ("x", "context", "x_pe", "context_pe", "x_mask")
            values = dict(zip(names, positional))
            values.update(keyword)
            arrays = {key: value.detach().cpu().numpy() for key, value in values.items()
                      if key in names and isinstance(value, torch.Tensor)}
            if name == "backbone":
                arrays["input"] = arrays["input"].astype(np.float32)
            directory = args.output / name.replace(".", "_")
            directory.mkdir(exist_ok=True)
            destination = directory / f"{len(saved):08d}.npz"
            np.savez_compressed(destination, **arrays)
            saved.append({"graph": name, "file": str(destination.relative_to(args.output)),
                          "source": current["path"], "group": current["group"], "scene": current["scene"],
                          "shapes": {key: list(value.shape) for key, value in arrays.items()}})
        return capture

    try:
        for name, module in targets:
            handles.append(module.register_forward_pre_hook(hook(name), with_kwargs=True))
        for index, record in enumerate(records):
            current = record
            image_path = args.manifest.resolve().parent.parent / record["path"]
            if record.get("bbox") is None:
                raise ValueError(f"Missing person bbox for {image_path}; annotate boxes before capture, especially for occluded people")
            if args.default_fov:
                raw = cv2.imread(str(image_path))
                if raw is None:
                    raise ValueError(f"Cannot read {image_path}")
                height, width = raw.shape[:2]
                intrinsics = [float(max(width, height)), float(max(width, height)), width / 2, height / 2]
            else:
                intrinsics = record.get("intrinsics") or config.get("intrinsics")
            if intrinsics is None:
                raise ValueError("Provide calibrated camera intrinsics")
            inputs = argparse.Namespace(image=image_path, intrinsics=intrinsics, bbox=[record["bbox"]],
                                       resolution=config.get("resolution"), max_persons=config.get("max_persons", 4))
            image, boxes, k = read_inputs(inputs)
            with torch.inference_mode():
                estimator.process_one_image(image, bboxes=boxes, cam_int=torch.from_numpy(k).unsqueeze(0), inference_type="full")
            print(f"Captured {index + 1}/{len(records)} images, {len(saved)} graph calls", flush=True)
            (args.output / "manifest.json").write_text(json.dumps(saved, indent=2))
    finally:
        for handle in handles:
            handle.remove()
    print(f"Saved calibration tensors to {args.output}")


if __name__ == "__main__":
    main()
