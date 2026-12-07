#!/usr/bin/env python3
"""Offline RGB + aligned depth SAM 3D Body inference (no ROS dependency)."""
import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.project.utils import add_model_arguments, read_inputs, load_inference_config


def main():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    known, _ = config_parser.parse_known_args()
    parser = argparse.ArgumentParser(description=__doc__, parents=[config_parser])
    try:
        defaults = load_inference_config(known.config)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(f"Invalid config: {exc}")
    add_model_arguments(parser, export=True)
    parser.add_argument("--resolution", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="Expected RGB/depth size; no automatic resize")
    parser.add_argument("--depth", type=Path, required=True, help="RGB-aligned single-channel depth PNG/TIFF or NPY")
    parser.add_argument("--depth-scale", type=float, default=0.001, help="Metres per stored unit; use 1 for metre NPY")
    parser.add_argument("--backend", choices=("torch", "onnx", "trt"), default="torch")
    parser.add_argument("--artifacts", type=Path, nargs="+", default=[Path("output/body_export")],
                        help="One or more component export directories")
    parser.add_argument("--output", type=Path, default=Path("output/body_inference"))
    parser.add_argument("--batch", type=int, default=3, help="Expected fixed component engine batch")
    parser.add_argument("--warmup", type=int, default=3, help="Initialization warmup iterations (default: 3)")
    parser.add_argument("--repeat", type=int, default=10, help="Measured iterations after warmup (default: 10)")
    parser.add_argument("--dinov3", type=Path, help="DINOv3 artifact directory or backbone engine file")
    parser.add_argument("--no-sam-mhr", action="store_true", help="Keep reference PyTorch SAM/MHR for backbone isolation tests")
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    if args.image is None or args.intrinsics is None:
        parser.error("--image and camera intrinsics (config or --intrinsics) are required")
    if args.warmup < 1 or args.repeat < 1:
        parser.error("--warmup and --repeat must be positive")
    if args.resolution is not None and any(value <= 0 for value in args.resolution):
        parser.error("--resolution values must be positive")
    import cv2
    import numpy as np
    from local_lib.utils.visualize import visualize_mesh_comparison
    from tools.project.utils import calibrate_depth
    from tools.project.runtime import configure_model_environment, load_model, attach_artifacts
    configure_model_environment()
    import torch

    def timestamp():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    print("\n=== Inference parameters ===", flush=True)
    print(f"Config: {args.config.resolve()}\nBackend: {args.backend}\n"
          f"Batch: {args.batch}\nWarmup: {args.warmup}\nMeasured runs: {args.repeat}\n"
          f"RGB: {args.image.resolve()}\nDepth: {args.depth.resolve()}\n"
          f"Intrinsics [fx, fy, cx, cy]: {args.intrinsics}\n"
          f"Depth scale: {args.depth_scale}\nOutput: {args.output.resolve()}", flush=True)
    total_start = timestamp()
    image, boxes, intrinsics = read_inputs(args)
    print(f"Input resolution: {image.shape[1]}x{image.shape[0]}", flush=True)
    detector = None
    pose_detector = None
    if getattr(args, "pose2d", None) and args.bbox is None:
        from tools.project.pose_detector import PoseDetector, CachedPoseDetector, nearest_bottom_indices
        pose_detector = PoseDetector(args.pose2d, args.backend, max_persons=300)
    print(f"YOLO pose: {Path(args.pose2d).resolve() if pose_detector is not None else 'disabled (explicit boxes or no model)'}\n"
          f"Max persons: {getattr(args, 'max_persons', 1)}", flush=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    def detect():
        nonlocal boxes, detector
        if pose_detector is not None:
            pose = pose_detector.run_human_detection(image_bgr, bbox_thr=0.5, nms_thr=0.3)
            indices = nearest_bottom_indices(pose["boxes"], image.shape, getattr(args, "max_persons", 1))
            boxes = pose["boxes"][indices]
            detector = CachedPoseDetector(boxes, pose["keypoints"][indices])
    depth = np.load(args.depth, allow_pickle=False) if args.depth.suffix.lower() == ".npy" else cv2.imread(str(args.depth), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2 or depth.shape != image.shape[:2]:
        parser.error("Depth must be single-channel and already aligned to RGB with identical HxW")
    if not np.isfinite(args.depth_scale) or args.depth_scale <= 0:
        parser.error("--depth-scale must be positive and finite")
    depth_m = depth.astype(np.float32) * args.depth_scale
    load_start = timestamp()
    if getattr(args, "pipeline", None):
        from tools.project.runtime import GraphRunner, run_pipeline
        pipeline_runner = GraphRunner(args.pipeline, args.backend)
        print(f"Model mode: unified pipeline\nPipeline: {Path(args.pipeline).resolve()}", flush=True)

        def infer_once():
            return run_pipeline(args.pipeline, args.backend, image, boxes, intrinsics, runner=pipeline_runner)
    else:
        model, cfg = load_model(args.checkpoint, args.mhr)
        print("Model mode: component pipeline", flush=True)
        print(f"Checkpoint: {Path(args.checkpoint).resolve()}\n"
              f"MHR asset (IK): {Path(args.mhr).resolve()}", flush=True)
        if args.backend == "torch":
            print("DINOv3 / SAM / MHR: PyTorch (configured engine paths ignored)", flush=True)
        else:
            for label, key in (("DINOv3", "dinov3"), ("SAM", "sam"), ("MHR artifact", "mhr_artifact")):
                path = getattr(args, key, None)
                print(f"{label}: {Path(path).resolve() if path else 'PyTorch/default'}", flush=True)
            if not any(getattr(args, key, None) for key in ("dinov3", "sam", "mhr_artifact")):
                print(f"Fallback artifact directories: {[str(Path(p).resolve()) for p in args.artifacts]}", flush=True)
        active_sam_mhr = args.backend != "torch" and not args.no_sam_mhr and getattr(args, "sam_mhr", None)
        print(f"SAM/MHR unified override: {Path(active_sam_mhr).resolve() if active_sam_mhr else 'disabled'}", flush=True)
        model_input_size = tuple(int(value) for value in cfg.MODEL.IMAGE_SIZE)
        print(f"Model input crop size: {model_input_size[0]}x{model_input_size[1]}", flush=True)
        if model_input_size != (512, 512):
            raise ValueError("Expected the reference SAM3DBodyEstimator crop size [512, 512]")
        if args.backend != "torch":
            components = [getattr(args, key, None) for key in ("dinov3", "sam", "mhr_artifact")]
            directories = [path if index == 0 or path.is_dir() else path.parent
                           for index, path in enumerate(components) if path]
            for directory in dict.fromkeys(directories or args.artifacts):
                attach_artifacts(model, directory, args.backend, args.batch)
        sam_mhr = getattr(args, "sam_mhr", None)
        if sam_mhr and not args.no_sam_mhr and args.backend != "torch":
            from tools.project.runtime import attach_sam_mhr
            attach_sam_mhr(model, sam_mhr if Path(sam_mhr).is_dir() else Path(sam_mhr).parent,
                           args.backend, args.batch)
        from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
        estimator = SAM3DBodyEstimator(model, cfg, human_detector=None)

        def infer_once():
            estimator.detector = detector
            result = estimator.process_one_image(image, bboxes=None if detector is not None else boxes,
                                                 cam_int=torch.from_numpy(intrinsics).unsqueeze(0),
                                                 bbox_thr=0.5, nms_thr=0.3,
                                                 hand_box_source="yolo_pose", inference_type="full")
            return result, estimator.faces
    load_ms = (timestamp() - load_start) * 1000
    warmup_start = timestamp()
    for _ in range(args.warmup):
        detect()
        infer_once()
    warmup_ms = (timestamp() - warmup_start) * 1000
    detection_samples = []
    inference_samples = []
    for _ in range(args.repeat):
        if pose_detector is not None:
            detection_start = timestamp()
            detect()
            detection_samples.append((timestamp() - detection_start) * 1000)
        inference_start = timestamp()
        persons, faces = infer_once()
        inference_samples.append((timestamp() - inference_start) * 1000)
    person_count = len(persons)
    print(f"Detected/inferred persons: {person_count}", flush=True)
    def report_samples(label, samples):
        values = np.asarray(samples, dtype=np.float64)
        return (f"{label} median={np.median(values):.2f} ms, mean={np.mean(values):.2f} ms, "
                f"p95={np.percentile(values, 95):.2f} ms")

    print(f"Performance ({args.warmup} warmup, {args.repeat} measured runs, "
          f"{person_count} person(s), input {image.shape[1]}x{image.shape[0]}): "
          f"{report_samples('3D', inference_samples)}")
    if detection_samples:
        print(f"Performance: {report_samples('YOLO', detection_samples)}")
    combined_samples = np.asarray(inference_samples) + (np.asarray(detection_samples) if detection_samples else 0)
    print(f"Performance: {report_samples('YOLO+3D', combined_samples)}")
    print(f"Initialization/3D model load: {load_ms:.2f} ms, warmup: {warmup_ms:.2f} ms")
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    overlay = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for i, person in enumerate(persons):
        threshold_names = ("min_samples", "min_depth_m", "max_depth_m", "max_local_std_m",
                           "mad_multiplier", "min_scale", "max_scale", "max_relative_mad")
        calibration = calibrate_depth(person, depth_m, intrinsics,
                                      **{key: defaults[key] for key in threshold_names if key in defaults})
        vertices = np.asarray(person["pred_vertices"]) + person["pred_cam_t"]
        joints = np.asarray(person["pred_keypoints_3d"]) + person["pred_cam_t"]
        if not np.isfinite(vertices).all() or not np.isfinite(joints).all():
            raise RuntimeError(f"Nonfinite model output for person {i}")
        np.savez_compressed(args.output / f"person_{i:03d}.npz", vertices_camera_m=vertices,
                            keypoints_camera_m=joints, faces=faces,
                            vertices=person["pred_vertices"], pred_cam_t=person["pred_cam_t"],
                            intrinsics=intrinsics)
        summaries.append({"person_id": i, "bbox": np.asarray(person["bbox"]).tolist(),
                          "depth_calibration": calibration, "keypoints_camera_m": joints.tolist(),
                          "mesh": f"person_{i:03d}.npz"})
    render_start = timestamp()
    overlay = visualize_mesh_comparison(overlay, persons, faces, args.mhr)
    render_ms = (timestamp() - render_start) * 1000
    payload = {"coordinate_frame": "RGB camera: x right, y down, z forward; metres",
               "backend": args.backend, "intrinsics": intrinsics.tolist(), "persons": summaries}
    (args.output / "result.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    if not cv2.imwrite(str(args.output / "overlay.jpg"), overlay):
        raise RuntimeError("Failed to save overlay")
    print(f"Timing: visualization={render_ms:.2f} ms, end-to-end={((timestamp() - total_start) * 1000):.2f} ms "
          "(includes initialization, warmup, measured runs and saving)")
    print(f"Saved {len(persons)} persons to {args.output}")


if __name__ == "__main__":
    main()
