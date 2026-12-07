"""Shared CLI, RGB input and depth calibration utilities for offline inference."""
from pathlib import Path
import warnings
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "weights/sam-3d-body-dinov3"


def load_inference_config(path):
    """Load CLI defaults and depth thresholds; resolve paths beside the YAML."""
    import yaml
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Config must contain a YAML mapping")
    for key in data:
        if key not in ("input", "model", "thresholds"):
            raise ValueError(f"Unknown config section: {key}")
    defaults = {}
    fields = {"input": {"resolution", "intrinsics", "depth_scale"},
              "model": {"checkpoint", "mhr", "backend", "artifacts", "pipeline", "dinov3", "sam",
                        "sam_mhr", "pose2d", "batch"},
              "thresholds": {"max_persons", "min_samples", "min_depth_m", "max_depth_m",
                             "max_local_std_m", "mad_multiplier", "min_scale", "max_scale", "max_relative_mad"}}
    for section, allowed in fields.items():
        values = data.get(section, {})
        if not isinstance(values, dict) or set(values) - allowed:
            raise ValueError(f"Invalid or unknown fields in {section}")
        defaults.update(values)
    for key in ("checkpoint", "mhr", "pipeline", "dinov3", "sam", "sam_mhr", "pose2d"):
        if defaults.get(key):
            value = Path(defaults[key])
            defaults[key] = (REPO_ROOT / value if str(value).startswith("weights/") else path.parent / value).resolve()
        elif key in defaults:
            defaults[key] = None
    if defaults.get("mhr") and defaults["mhr"].suffix in (".engine", ".onnx"):
        defaults["mhr_artifact"] = defaults.pop("mhr")
    if defaults.get("sam_mhr") and defaults["sam_mhr"].suffix not in (".engine", ".onnx"):
        raise ValueError("model.sam_mhr must point at a unified .engine or .onnx graph")
    if type(defaults.get("batch", 3)) is not int or defaults.get("batch", 3) < 1:
        raise ValueError("model.batch must be a positive integer")
    if "artifacts" in defaults:
        if not isinstance(defaults["artifacts"], list) or not defaults["artifacts"]:
            raise ValueError("model.artifacts must be a nonempty list")
        defaults["artifacts"] = [(path.parent / value).resolve() for value in defaults["artifacts"]]
    resolution = defaults.get("resolution")
    if resolution is not None and (not isinstance(resolution, list) or len(resolution) != 2
                                   or any(type(v) is not int or v <= 0 for v in resolution)):
        raise ValueError("input.resolution must be [width, height] or null")
    intrinsics = defaults.get("intrinsics")
    if intrinsics is not None and (len(intrinsics) != 4 or not np.isfinite(intrinsics).all()
                                   or intrinsics[0] <= 0 or intrinsics[1] <= 0):
        raise ValueError("input.intrinsics must be finite [fx, fy, cx, cy] with positive fx/fy")
    for key in fields["thresholds"] | {"depth_scale"}:
        if key in defaults and (isinstance(defaults[key], bool) or not np.isfinite(defaults[key]) or defaults[key] <= 0):
            raise ValueError(f"{key} must be positive and finite")
    for key in ("max_persons", "min_samples"):
        if key in defaults and type(defaults[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if defaults.get("max_persons", 4) > 4:
        raise ValueError("max_persons cannot exceed 4")
    for low, high, a, b in (("min_depth_m", "max_depth_m", 0.1, 10), ("min_scale", "max_scale", 0.3, 3)):
        if defaults.get(low, a) >= defaults.get(high, b):
            raise ValueError(f"{low} must be smaller than {high}")
    if defaults.get("backend", "torch") not in ("torch", "onnx", "trt"):
        raise ValueError("model.backend must be torch, onnx or trt")
    return defaults


def add_model_arguments(parser, *, export=False):
    parser.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "model.ckpt")
    parser.add_argument("--mhr", type=Path, default=MODEL_DIR / "assets/mhr_model.pt")
    parser.add_argument("--image", type=Path, required=not export)
    parser.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"), required=not export)
    parser.add_argument("--bbox", type=float, nargs=4, action="append", metavar=("X1", "Y1", "X2", "Y2"),
                        help="Repeat for multiple persons; defaults to the whole image (single person)")


def read_inputs(args):
    import cv2
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Cannot read RGB image: {args.image}")
    fx, fy, cx, cy = args.intrinsics
    if not np.isfinite(args.intrinsics).all() or fx <= 0 or fy <= 0:
        raise ValueError("Camera intrinsics must be finite with positive fx/fy")
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    height, width = image.shape[:2]
    if getattr(args, "resolution", None) is not None and list(args.resolution) != [width, height]:
        raise ValueError(f"RGB size {width}x{height} differs from configured resolution {args.resolution}")
    boxes = np.asarray(args.bbox or [[0, 0, width, height]], dtype=np.float32)
    if (not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2])
            or np.any(boxes[:, :2] < 0) or np.any(boxes[:, 2:] > [width, height])):
        raise ValueError("Bounding boxes must be finite positive-area xyxy boxes within the image")
    if len(boxes) > getattr(args, "max_persons", 4):
        raise ValueError("Number of bounding boxes exceeds max_persons (at most four)")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), boxes, intrinsics


def calibrate_depth(person, depth_m, intrinsics, min_samples=200, *, min_depth_m=0.1, max_depth_m=10.0,
                    max_local_std_m=0.03, mad_multiplier=3.0, min_scale=0.3, max_scale=3.0,
                    max_relative_mad=0.5):
    """Use nearest projected mesh samples; scale all metric outputs together.

    The depth image must already be aligned to RGB. Invalid or inconsistent
    measurements leave the monocular prediction intact and return a reason.
    """
    points = np.asarray(person["pred_vertices"], dtype=np.float64) + person["pred_cam_t"]
    height, width = depth_m.shape
    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 1e-4)
    points = points[valid]
    if not len(points):
        return {"applied": False, "reason": "no positive mesh depth"}
    projected = points @ intrinsics.T
    uv = np.rint(projected[:, :2] / projected[:, 2:3]).astype(np.int64)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    uv, z = uv[inside], points[inside, 2]
    order = np.argsort(z)
    _, first = np.unique(uv[order, 1] * width + uv[order, 0], return_index=True)
    nearest = order[first]
    uv, z = uv[nearest], z[nearest]
    padded = np.pad(depth_m, 2, constant_values=np.nan)
    offsets = np.arange(5)
    patches = padded[uv[:, 1, None, None] + offsets[None, :, None],
                     uv[:, 0, None, None] + offsets[None, None, :]]
    patches = np.where(np.isfinite(patches) & (patches > min_depth_m) & (patches < max_depth_m), patches, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sensor = np.nanmedian(patches, axis=(1, 2))
        spread = np.nanstd(patches, axis=(1, 2))
    good = np.isfinite(sensor) & (spread <= max_local_std_m)
    ratios = sensor[good] / z[good]
    if ratios.size < min_samples:
        return {"applied": False, "reason": "insufficient valid depth samples", "samples": int(ratios.size)}
    rho = float(np.median(ratios))
    mad = float(np.median(np.abs(ratios - rho)))
    if mad > 1e-9:
        ratios = ratios[np.abs(ratios - rho) <= mad_multiplier * mad]
    if ratios.size < min_samples:
        return {"applied": False, "reason": "insufficient inlier depth samples"}
    rho = float(np.median(ratios))
    if not min_scale <= rho <= max_scale or np.median(np.abs(ratios - rho)) / rho > max_relative_mad:
        return {"applied": False, "reason": "inconsistent sensor/model scale", "rho": rho}
    for name in ("pred_vertices", "pred_cam_t", "pred_keypoints_3d", "pred_joint_coords"):
        if person.get(name) is not None:
            person[name] = np.asarray(person[name], dtype=np.float32) * rho
    person["depth_scale"] = rho
    return {"applied": True, "rho": rho, "samples": int(ratios.size)}
