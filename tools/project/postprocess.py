"""Post-processing of the raw per-person model output.

Ported from the reference ``Cam3DBodyInferRos`` ``mesh3d/postprocess.py`` so
the 3D results can be filtered and ordered without depending on that
repository.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def filter_persons_by_keypoint_distance(
    results: List[Dict[str, np.ndarray]],
    keypoint_indices: List[int],
    max_distance_m: float,
) -> List[Dict[str, np.ndarray]]:
    """Drop a person only when all configured keypoints exceed the distance limit.

    The people that survive the filter are returned sorted by the mean depth of
    their configured keypoints -- the camera-frame ``z`` of the keypoint
    positions -- from the smallest to the largest value, i.e. from the nearest
    to the farthest person.
    """
    if max_distance_m != -1 and max_distance_m <= 0:
        raise ValueError("max_keypoint_camera_distance_m must be -1 or greater than 0")

    # Without keypoint indices there is neither a distance to filter on nor a
    # mean depth to sort by, so the results are returned untouched.
    if not keypoint_indices:
        return results

    filtered = []
    mean_depths = []
    for person_index, result in enumerate(results):
        vertices = np.asarray(result["pred_vertices"], dtype=np.float64).reshape(-1, 3)
        cam_t = np.asarray(result["pred_cam_t"], dtype=np.float64).reshape(3)
        distances = []
        depths = []
        for raw_index in keypoint_indices:
            index = int(raw_index)
            if index < 0:
                index += len(vertices)
            if index < 0 or index >= len(vertices):
                continue
            point_camera = vertices[index] + cam_t
            distance = float(np.linalg.norm(point_camera))
            if np.isfinite(distance):
                distances.append(distance)
                depths.append(float(point_camera[2]))

        # If none of the configured indices exist, do not discard the result.
        if (
            max_distance_m != -1
            and distances
            and all(distance > max_distance_m for distance in distances)
        ):
            print(
                f"[filter] Dropping person {person_index}: all {len(distances)} "
                f"configured keypoints are farther than {max_distance_m:.3f}m "
                f"(nearest {min(distances):.3f}m)"
            )
            continue
        filtered.append(result)
        # A person without any valid keypoint has no mean depth, so it is
        # sorted to the end.
        mean_depths.append(float(np.mean(depths)) if depths else float("inf"))

    # ``sorted`` is stable, so people sharing the same mean depth keep their
    # original relative order.
    order = sorted(range(len(filtered)), key=lambda index: mean_depths[index])
    return [filtered[index] for index in order]
