"""Mesh visualization matching Cam3DBodyInferRos (BGR original | mesh)."""
from functools import lru_cache
import re

import cv2
import numpy as np


@lru_cache(maxsize=2)
def _body_part_colors(mhr_path):
    """Assign the reference tab20 colours by primary MHR skinning joint."""
    import torch
    model = torch.jit.load(str(mhr_path), map_location="cpu")
    names = list(model.character_torch.skeleton.joint_names)
    groups = {}
    joint_groups = []
    for name in names:
        lower = name.lower()
        if any(part in lower for part in ("eye", "tongue", "teeth", "brow", "cheek", "lip", "ear", "nose", "body_world")):
            key = "zero_weight"
        elif any(part in lower[2:] for part in ("thumb", "index", "middle", "ring", "pinky", "wrist")):
            key = f"{lower[:2]}hand"
        elif any(part in lower[2:] for part in ("foot", "talocrural", "subtalar", "transversetarsal", "ball")):
            key = f"{lower[:2]}_foot"
        else:
            key = re.sub(r"(_null|_twist\d*|\d+|_twist\d_proc)$", "", name).rstrip("_")
        joint_groups.append(groups.setdefault(key, len(groups)))
    # Rounded palette used verbatim by the reference renderer, not full-precision tab20.
    from matplotlib import colormaps
    palette = np.round(np.asarray(colormaps["tab20"].colors), 3)
    lbs = model.character_torch.linear_blend_skinning
    vert = lbs.vert_indices_flattened.cpu().numpy().astype(np.int64)
    joint = lbs.skin_indices_flattened.cpu().numpy().astype(np.int64)
    weight = lbs.skin_weights_flattened.cpu().numpy()
    order = np.lexsort((weight, vert))[::-1]
    vertices, first = np.unique(vert[order], return_index=True)
    primary = joint[order[first]]
    colors = np.zeros((int(vert.max()) + 1, 3), dtype=np.uint8)
    colors[vertices] = (palette[np.asarray(joint_groups)[primary]] * 255).round().clip(0, 255).astype(np.uint8)
    return colors


def visualize_mesh_comparison(image, persons, faces, mhr_path):
    """Use reference model focal/center projection and opaque body-part meshes.

    Input/output are BGR. Rendering uses model focal_length, not the sensor
    intrinsics: this is the projection contract used by the reference renderer.
    """
    import os
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    import trimesh
    from sam_3d_body.visualization.renderer import create_raymond_lights

    canvas = image.copy()
    if not persons:
        return np.concatenate([image, canvas], axis=1)
    if faces is None or np.asarray(faces).size == 0:
        raise ValueError("Mesh faces are required")
    colors = _body_part_colors(str(mhr_path))
    height, width = image.shape[:2]
    rotation = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    renderer = pyrender.OffscreenRenderer(viewport_height=height, viewport_width=width)
    try:
        for person in sorted(persons, key=lambda p: float(np.asarray(p["pred_cam_t"]).reshape(3)[2]), reverse=True):
            vertices = np.asarray(person["pred_vertices"])
            translation = np.asarray(person["pred_cam_t"], dtype=np.float64).reshape(3).copy()
            focal = float(np.asarray(person["focal_length"]).reshape(-1)[0])
            if not (np.isfinite(vertices).all() and np.isfinite(translation).all() and np.isfinite(focal)):
                raise ValueError("Nonfinite mesh or camera parameters")
            translation[0] *= -1
            mesh = pyrender.Mesh.from_trimesh(trimesh.Trimesh(
                vertices=vertices, faces=faces, vertex_colors=colors, process=False), smooth=False)
            scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=(0.3, 0.3, 0.3))
            scene.add(mesh, pose=trimesh.transformations.translation_matrix(-translation) @ rotation)
            scene.add(pyrender.IntrinsicsCamera(fx=focal, fy=focal, cx=width / 2, cy=height / 2, zfar=1e12), pose=np.eye(4))
            for node in create_raymond_lights():
                scene.add_node(node)
            rgba, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
            mask = rgba[:, :, 3] > 0
            canvas[mask] = rgba[:, :, :3][mask][:, ::-1]
    finally:
        renderer.delete()
    return np.concatenate([image, canvas], axis=1)


def draw_camera_points(image, points, intrinsics, *, stride=1, color=(0, 220, 80), radius=1):
    """Optional diagnostic projection; not the reference mesh visualization."""
    points = np.asarray(points)[::stride]
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)]
    projected = points @ np.asarray(intrinsics).T
    uv = np.rint(projected[:, :2] / projected[:, 2:3])
    overlay = image.copy()
    height, width = image.shape[:2]
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    for u, v in uv[inside].astype(np.int64):
        cv2.circle(overlay, (int(u), int(v)), radius, color, -1)
    return overlay
