"""Official MHR body-part segmentation for the depth-scale torso gate.

Verbatim port of the reference ``Cam3DBodyInferRos`` ``mesh3d/mhr_parts.py``
(itself a port of Meta's ``mhr_create_segmentation`` example) so the depth
calibration can reproduce the reference behaviour without depending on the
reference repository.

Only the pieces the depth pipeline needs are kept: the joint-name grouping,
the dense skinning reconstruction and :func:`body_part_colors`, which yields
the per-vertex semantic labels used to select the ``r_clavicle`` /
``l_clavicle`` torso group.

The MHR TorchScript asset (``assets/mhr_model.pt``) is read-only; this module
never writes to it.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from functools import reduce
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------- upstream data
# Joint name substrings for grouping (verbatim from the MHR example).
ZERO_WEIGHT_PARTS = {
    "eye",
    "tongue",
    "teeth",
    "brow",
    "cheek",
    "lip",
    "ear",
    "nose",
    "body_world",
}
HAND_PARTS = {"thumb", "index", "middle", "ring", "pinky", "wrist"}
FOOT_PARTS = {"foot", "talocrural", "subtalar", "transversetarsal", "ball"}

# matplotlib tab20 colormap (20 distinct colors, verbatim from the MHR example).
TAB20_COLORS = np.array(
    [
        [0.122, 0.467, 0.706],
        [0.682, 0.780, 0.910],
        [1.000, 0.498, 0.055],
        [1.000, 0.733, 0.471],
        [0.173, 0.627, 0.173],
        [0.596, 0.875, 0.541],
        [0.839, 0.153, 0.157],
        [1.000, 0.596, 0.588],
        [0.580, 0.404, 0.741],
        [0.773, 0.690, 0.835],
        [0.549, 0.337, 0.294],
        [0.769, 0.612, 0.580],
        [0.890, 0.467, 0.761],
        [0.969, 0.714, 0.824],
        [0.498, 0.498, 0.498],
        [0.780, 0.780, 0.780],
        [0.737, 0.741, 0.133],
        [0.859, 0.859, 0.553],
        [0.090, 0.745, 0.812],
        [0.620, 0.855, 0.898],
    ]
)


def joint_group_key(name: str) -> str:
    """Map a joint name to its semantic group key (verbatim port).

    Groups joints by:

    - Zero-weight facial/body joints (eye, tongue, ...)
    - Hand joints (fingers + wrist, prefixed by side)
    - Foot joints (foot bones, prefixed by side)
    - Otherwise, strip trailing indices/suffixes to merge subparts
      (e.g. ``"l_upleg_twist2"`` -> ``"l_upleg"``)

    Note: upstream builds the foot key as ``f"{lower[:2]}_foot"``, and since
    ``lower[:2]`` already carries the ``l_``/``r_`` separator the key ends up
    with a double underscore (``l__foot``). It is kept verbatim here because
    the key is part of the group identity that fixes the tab20 colour order.
    """
    lower = name.lower()

    if any(part in lower for part in ZERO_WEIGHT_PARTS):
        return "zero_weight"

    # Check after the 2-char side prefix (e.g. "l_" or "r_")
    suffix = lower[2:]
    if any(part in suffix for part in HAND_PARTS):
        return f"{lower[:2]}hand"
    if any(part in suffix for part in FOOT_PARTS):
        return f"{lower[:2]}_foot"

    # Strip trailing subpart indices: _null, _twist2, _twist1_proc, or bare digits
    key = re.sub(r"(_null|_twist\d*|\d+|_twist\d_proc)$", "", name).rstrip("_")
    return key


def build_joint_groups(joint_names: List[str]) -> Dict[str, List[int]]:
    """Group joint indices by their semantic group key (order = first sighting)."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, name in enumerate(joint_names):
        groups[joint_group_key(name)].append(idx)
    return groups


# ------------------------------------------------------------------ model access
_MHR_MODEL_CACHE: Dict[str, object] = {}
_PARTS_CACHE: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {}

# Default location of the MHR asset. Callers set this from the resolved
# ``model.mhr`` config entry so every helper resolves the same file the mesh
# faces come from.
_DEFAULT_MHR_PATH: str = ""


def set_default_mhr_path(mhr_path: str) -> None:
    """Remember the MHR asset to use when no explicit path is given."""
    global _DEFAULT_MHR_PATH
    _DEFAULT_MHR_PATH = str(mhr_path or "")


def resolve_mhr_model_path(mhr_path: str = "") -> str:
    """Locate ``mhr_model.pt`` (mesh faces + rig joint names + skinning)."""
    candidates = [
        mhr_path,
        _DEFAULT_MHR_PATH,
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not locate the MHR model to read the mesh faces from. "
        "Set model.mhr (or pass an explicit path) to the mhr_model.pt file "
        "that ships with the SAM 3D Body checkpoint."
    )


def load_mhr_model(mhr_path: str = "", path: Optional[str] = None):
    """Load (and cache) the TorchScript MHR model."""
    import torch

    resolved = path or resolve_mhr_model_path(mhr_path)
    if resolved not in _MHR_MODEL_CACHE:
        _MHR_MODEL_CACHE[resolved] = torch.jit.load(resolved, map_location="cpu")
    return _MHR_MODEL_CACHE[resolved]


def mesh_faces(model) -> np.ndarray:
    """Mesh topology ``(F, 3)`` of the MHR template."""
    return model.character_torch.mesh.faces.detach().cpu().numpy().astype(np.int64)


def _dense_skin_weights(model) -> Tuple[np.ndarray, np.ndarray]:
    """Dense ``(n_verts, n_influences)`` skinning joint indices and weights.

    ``linear_blend_skinning`` stores the skinning in COO form
    (``vert_indices_flattened``/``skin_indices_flattened``/
    ``skin_weights_flattened``). ``pymomentum``'s ``SkinWeights`` exposes the
    same data densely with each vertex's influences sorted by *decreasing*
    weight, so the columns are rebuilt in exactly that order.
    """
    lbs = model.character_torch.linear_blend_skinning
    vert = lbs.vert_indices_flattened.detach().cpu().numpy().astype(np.int64)
    joint = lbs.skin_indices_flattened.detach().cpu().numpy().astype(np.int64)
    weight = lbs.skin_weights_flattened.detach().cpu().numpy().astype(np.float64)

    n_verts = int(vert.max()) + 1
    n_infl = int(np.bincount(vert, minlength=n_verts).max())
    index = np.zeros((n_verts, n_infl), dtype=np.int64)
    weights = np.zeros((n_verts, n_infl), dtype=np.float64)
    cursor = np.zeros(n_verts, dtype=np.int64)

    # lexsort -> ascending (vertex, weight); walking it backwards visits every
    # vertex with its strongest influence first, so column 0 is the "primary
    # influence" the upstream hard assignment relies on.
    for entry in np.lexsort((weight, vert))[::-1]:
        v = vert[entry]
        c = cursor[v]
        index[v, c] = joint[entry]
        weights[v, c] = weight[entry]
        cursor[v] += 1
    return index, weights


def compute_part_weights(
    groups: Dict[str, List[int]],
    skin_index: np.ndarray,
    skin_weight: np.ndarray,
    hard_assignment: bool = False,
) -> np.ndarray:
    """Per-group, per-vertex weights (port of the upstream helper)."""
    if hard_assignment:
        effective_weights = np.zeros_like(skin_weight)
        effective_weights[:, 0] = 1.0
    else:
        effective_weights = skin_weight

    weights = []
    for joint_indices in groups.values():
        masks = [skin_index == j for j in joint_indices]
        combined_mask = reduce(np.logical_or, masks)
        weights.append((combined_mask * effective_weights).sum(axis=1))
    return np.asarray(weights)


def body_part_colors(mhr_path: str = "") -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Official per-vertex body-part colours of the MHR template mesh.

    Returns ``(colors, labels, group_names)``:

    * ``colors``: ``(V, 3)`` uint8, matplotlib tab20 as upstream produces them,
    * ``labels``: ``(V,)`` int index into ``group_names`` (``-1`` for a vertex
      without a primary influence, which does not occur for this rig),
    * ``group_names``: the ordered 20 semantic groups (order == tab20 index).

    The result depends only on the rig topology, so it is computed once per
    process and shared by every detected person.
    """
    path = resolve_mhr_model_path(mhr_path)
    if path in _PARTS_CACHE:
        return _PARTS_CACHE[path]

    model = load_mhr_model(path=path)
    joint_names = list(model.character_torch.skeleton.joint_names)
    groups = build_joint_groups(joint_names)
    skin_index, skin_weight = _dense_skin_weights(model)
    part_weights = compute_part_weights(
        groups, skin_index, skin_weight, hard_assignment=True
    )

    # Upstream: mesh.visual.vertex_colors = (part_weights.T @ TAB20_COLORS * 255)
    colors = (part_weights.T @ TAB20_COLORS * 255.0).round().clip(0, 255).astype(np.uint8)
    assigned = part_weights.sum(axis=0) > 0
    labels = np.where(assigned, part_weights.argmax(axis=0), -1)
    group_names = list(groups)

    print(
        f"MHR body-part segmentation from {path}: {len(group_names)} groups, "
        f"{int(assigned.sum())}/{labels.shape[0]} vertices assigned"
    )
    _PARTS_CACHE[path] = (colors, labels, group_names)
    return _PARTS_CACHE[path]
