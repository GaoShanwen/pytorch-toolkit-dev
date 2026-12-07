"""YOLO-Pose person detection that returns boxes *and* COCO-17 keypoints.

Parity module for the reference ``Cam3DBodyInferRos`` detection path.

The reference runtime feeds the 3D estimator through a **detector** object
(``mesh3d/runner.py`` -> ``mesh3d/detection_source.py``) instead of an
explicit ``bboxes`` array, because ``hand_box_source="yolo_pose"`` needs the
wrist keypoints that the estimator only reads from the detector result. This
module provides that detector for the offline toolkit, on top of the raw
ONNX / TensorRT YOLO-Pose graph.

Colour convention
-----------------
The reference calls ``ultralytics`` ``model.track(image_bgr, ...)``.
Ultralytics' ``Predictor.preprocess`` does ``im.flip(1)  # BGR to RGB``
before ``/255``, so the **raw exported graph expects RGB**. The estimator's
``process_one_image`` likewise converts its RGB input to BGR before calling
the detector. This module therefore converts the BGR image the estimator
hands it back to RGB before feeding the graph, and undoes the letterbox on
the way back so the returned coordinates are in the original image frame.

Letterbox parity
----------------
The reference relies on ultralytics' own ``LetterBox`` + ``scale_coords`` /
``scale_boxes``. This module reuses those exact functions so the box and
keypoint coordinates are numerically identical to the reference path rather
than re-derived.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

# COCO-17 keypoint order used by YOLO-Pose.
COCO_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
NUM_COCO_KEYPOINTS = len(COCO_KEYPOINT_NAMES)


def nearest_bottom_indices(boxes, image_shape, max_persons: int):
    """Rank box bottom centers by pixel distance to the image bottom center.

    Verbatim port of the reference ``mesh3d/runner.py``
    ``_nearest_bottom_indices``: the person whose box bottom-center is
    closest to the bottom-center of the image is considered the closest to the
    camera. The sort is stable, so equal distances keep the input order.
    """
    boxes = np.asarray(boxes).reshape(-1, 4)
    height, width = image_shape[:2]
    dx = (boxes[:, 0] + boxes[:, 2]) * 0.5 - width * 0.5
    dy = boxes[:, 3] - height
    indices = np.argsort(dx * dx + dy * dy, kind="stable")
    return indices[:max_persons] if max_persons > 0 else indices


def letterbox_image(image: np.ndarray, imgsz: int = 640):
    """Apply ultralytics' ``LetterBox`` exactly as the reference pipeline does.

    Returns ``(canvas, ratio, pad_w, pad_h)`` where ``canvas`` is the padded
    image the raw graph consumes and the padding values are the offsets that
    undo the transform.
    """
    from ultralytics.data.augment import LetterBox

    letterbox = LetterBox(imgsz, auto=False, scale_fill=False, stride=32)
    canvas = letterbox(image=image)
    params = letterbox.get_params({"img": image})
    # ``top``/``left`` are the offsets of the resized image inside the canvas.
    return canvas, params["ratio"][0], float(params["left"]), float(params["top"])


def undo_letterbox_boxes(boxes: np.ndarray, image_shape: Tuple[int, int], canvas_shape=(640, 640)) -> np.ndarray:
    """Map ``xyxy`` boxes from the letterboxed canvas back to the original frame.

    Uses ultralytics' ``scale_boxes`` so the numbers match the reference path
    bit for bit.
    """
    from ultralytics.utils.ops import scale_boxes

    if len(boxes) == 0:
        return np.asarray(boxes, dtype=np.float32).reshape(0, 4)
    scaled = scale_boxes(canvas_shape, np.asarray(boxes, dtype=np.float32).copy(), image_shape)
    return np.asarray(scaled, dtype=np.float32).reshape(-1, 4)


def undo_letterbox_keypoints(keypoints: np.ndarray, image_shape: Tuple[int, int], canvas_shape=(640, 640)) -> np.ndarray:
    """Map ``(N, 17, 3)`` keypoints from the canvas back to the original frame.

    Uses ultralytics' ``scale_coords``, the same call the pose predictor uses
    (``ops.scale_coords(img.shape[2:], pred_kpts, orig_img.shape)``).
    """
    from ultralytics.utils.ops import scale_coords

    if len(keypoints) == 0:
        return np.asarray(keypoints, dtype=np.float32).reshape(0, NUM_COCO_KEYPOINTS, 3)
    scaled = scale_coords(canvas_shape, np.asarray(keypoints, dtype=np.float32).copy(), image_shape)
    return np.asarray(scaled, dtype=np.float32).reshape(-1, NUM_COCO_KEYPOINTS, 3)


class PoseDetector:
    """Detector-compatible wrapper around a raw YOLO-Pose ONNX/TRT graph.

    Implements ``run_human_detection`` with the reference signature so the
    estimator can consume it directly, returning the reference's dict shape
    ``{"boxes": (N, 4), "keypoints": (N, 17, 3)}`` in the **original** image
    pixel frame.
    """

    name = "yolo_pose"

    def __init__(
        self,
        graph_path,
        backend: str,
        imgsz: int = 640,
        conf_thr: float = 0.15,
        iou_thr: float = 0.5,
        max_persons: int = 1,
        device: str = "cuda",
        runner: Optional[Any] = None,
    ) -> None:
        from .runtime import GraphRunner

        self.imgsz = int(imgsz)
        self.conf_thr = float(conf_thr)
        self.iou_thr = float(iou_thr)
        self.max_persons = int(max_persons)
        self.device = device
        self._runner = runner if runner is not None else GraphRunner(graph_path, backend)
        self._last_masks = None

    # ------------------------------------------------------------------ API
    @property
    def last_masks(self):
        return self._last_masks

    def run_human_detection(
        self,
        img,
        det_cat_id: int = 0,
        bbox_thr: Optional[float] = None,
        nms_thr: Optional[float] = None,
        default_to_full_image: bool = False,
        **kwargs: Any,
    ) -> Dict[str, np.ndarray]:
        """Run the pose graph and return boxes + keypoints in image pixels.

        ``img`` is the BGR image the estimator hands to the detector (the
        estimator converts its RGB input to BGR before calling us). The raw
        graph expects RGB, so the channels are swapped here; the returned
        coordinates are pixels, so no swap is needed on the way back.
        """
        import cv2
        import torch

        conf = self.conf_thr if bbox_thr is None else float(bbox_thr)
        iou = self.iou_thr if nms_thr is None else float(nms_thr)
        height, width = img.shape[:2]

        # The estimator always converts its RGB input to BGR before the
        # detector call, so `img` is BGR here; the exported graph wants RGB
        # (ultralytics does `im.flip(1)  # BGR to RGB` in preprocess).
        rgb = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB)

        canvas, _ratio, _pad_w, _pad_h = letterbox_image(rgb, self.imgsz)
        tensor = (
            torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1)[None]))
            .cuda()
            .float()
            / 255
        )
        prediction = self._runner({self._runner.inputs[0]: tensor})[0]
        detections = self._nms(prediction, conf, iou)

        boxes = np.empty((0, 4), dtype=np.float32)
        keypoints = np.empty((0, NUM_COCO_KEYPOINTS, 3), dtype=np.float32)
        if len(detections):
            # detections columns: x1,y1,x2,y2,conf,cls, then 17*(x,y,conf)
            boxes = detections[:, :4].astype(np.float32)
            kpts = detections[:, 6:].astype(np.float32).reshape(-1, NUM_COCO_KEYPOINTS, 3)
            boxes = undo_letterbox_boxes(boxes, (height, width), canvas.shape[:2])
            keypoints = undo_letterbox_keypoints(kpts, (height, width), canvas.shape[:2])

        if len(boxes) == 0 and default_to_full_image:
            boxes = np.array([[0, 0, width, height]], dtype=np.float32)
            keypoints = np.zeros((1, NUM_COCO_KEYPOINTS, 3), dtype=np.float32)

        return {"boxes": boxes, "keypoints": keypoints}

    # -------------------------------------------------------------- internals
    def _nms(self, prediction, conf: float, iou: float):
        """Decode the raw graph output into an ``(N, 6 + 51)`` detection array."""
        from ultralytics.utils.nms import non_max_suppression

        return non_max_suppression(
            prediction,
            conf_thres=conf,
            iou_thres=iou,
            nc=1,
            max_det=max(self.max_persons, 1) if self.max_persons > 0 else 300,
        )[0].detach().cpu().numpy()


class CachedPoseDetector:
    """Detector that replays a previously computed pose result.

    Used to hand the estimator a detector (instead of explicit ``bboxes``)
    while keeping the wrist keypoints of the original detection. This is the
    offline equivalent of the reference ``CachedDetectionDetector``.
    """

    name = "detection2d_cache"

    def __init__(self, boxes: np.ndarray, keypoints: Optional[np.ndarray] = None) -> None:
        from .detection_source import CachedDetectionDetector

        self._delegate = CachedDetectionDetector(boxes, keypoints)

    def set_detection(self, boxes: np.ndarray, keypoints: Optional[np.ndarray] = None) -> None:
        self._delegate.set_detection(boxes, keypoints)

    def run_human_detection(self, img, **kwargs: Any) -> Dict[str, np.ndarray]:
        return self._delegate.run_human_detection(img, **kwargs)

    @property
    def last_masks(self):
        return self._delegate.last_masks
