"""Adapt cached 2D detection results to the estimator's detector interface.

Ported from the reference ``Cam3DBodyInferRos`` ``mesh3d/detection_source.py``.

``SAM3DBodyEstimator.process_one_image`` only calls
``self.detector.run_human_detection(img, ...)`` when ``bboxes=None``; in that
call it takes both the boxes and the COCO-17 keypoints, and uses the wrist
keypoints to compute the hand boxes (``hand_box_source="yolo_pose"``).

So this module provides a "fake detector": it runs no network and simply
returns the already-computed detection results. That way the 3D stage neither
re-detects nor loses the YOLO-Pose hand prior.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class CachedDetectionDetector:
    """Implements the parts of the ``HumanDetector`` interface the estimator uses.

    ``boxes`` are ``(N, 4)`` xyxy pixel coordinates in the *original* image
    frame; ``keypoints`` are ``(N, 17, 3)`` COCO-17 keypoints in the same
    frame, with the third channel holding the confidence.
    """

    name = "detection2d_cache"

    def __init__(self, boxes: np.ndarray, keypoints: Optional[np.ndarray] = None):
        self.set_detection(boxes, keypoints)

    def set_detection(self, boxes: np.ndarray, keypoints: Optional[np.ndarray] = None) -> None:
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if keypoints is None:
            keypoints = np.zeros((len(boxes), 17, 3), dtype=np.float32)
        # **原始关键点**：3D 的手部框先验要用手腕的原始坐标与置信度。
        # 任何置信度过滤 / 平滑只影响派生视图，不影响这里 ——
        # 否则低置信度的原始手腕会被清零，手部框退化成人体中心。
        keypoints = np.asarray(keypoints, dtype=np.float32).reshape(-1, 17, 3)

        # 关键点数量必须与 boxes 对齐；不一致时退化成"没有关键点"。
        if len(boxes) != len(keypoints):
            keypoints = np.zeros((len(boxes), 17, 3), dtype=np.float32)

        # **最后一道防线**：丢掉退化框（宽或高非正）。这类框通常来自跟踪器
        # 的 Kalman 预测异常（x2 < x1）。它们若进入 3D 的裁剪链路，会算出
        # 负的 crop_size，最终炸在
        # "Trying to create tensor with negative dimension -941: [0, -941]"。
        # 3D 侧不应该因为上游一个坏框就整帧失败。
        if boxes.size:
            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            valid = (widths > 0) & (heights > 0)
            if not valid.all():
                dropped = int((~valid).sum())
                print(
                    f"[detection2d_cache] 丢弃 {dropped} 个退化检测框"
                    f"（宽或高非正，通常来自跟踪器的 Kalman 预测异常）"
                )
                boxes = boxes[valid]
                keypoints = keypoints[valid]

        self._result: Dict[str, Any] = {
            "boxes": boxes,
            "keypoints": keypoints,
        }
        # 2D 阶段不产生实例 mask；保持属性存在以兼容 HumanDetector 的接口。
        self.last_masks = None

    def run_human_detection(self, img, **kwargs: Any) -> Dict[str, Any]:
        """忽略入参图像，直接返回缓存的 2D 结果（形状与 yolo_pose 一致）。"""
        return self._result

    # 少数调用方会读这两个属性；这里保持与 HumanDetector 一致的形态。
    def sam3_run(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError("CachedDetectionDetector 不做分割")
