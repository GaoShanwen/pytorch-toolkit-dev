"""Global depth-scale (``rho``) estimation for SAM 3D Body predictions.

Ported from the reference ``Cam3DBodyInferRos`` ``mesh3d/depth_scale.py`` so
the mesh depth can be corrected against the sensor's depth map with the same
numerics, gates and fallbacks as the reference implementation.

Design note (why only a *global scale* is corrected)
-----------------------------------------------------
The model's camera-frame points (``pred_vertices + pred_cam_t``) are projected
with the RGB intrinsics::

    u = fx * (vx + tx) / (vz + tz) + cx
    v = fy * (vy + ty) / (vz + tz) + cy

Overwriting ``pred_cam_t[2]`` (tz) alone would change the denominator
non-uniformly across the mesh (the body has a 0.3-0.4 m depth extent), i.e. it
would *reshape* the 2D projection instead of translating the mesh along Z. That
is why this module only applies a single scalar ``rho`` to **every**
camera-frame point::

    rho = median(sensor_z[pixel] / model_z[pixel])   over the mesh's nearest
                                                    (z-buffered) surface
    pred_vertices *= rho
    pred_cam_t    *= rho

Scaling every point by the same scalar leaves ``x/z`` and ``y/z`` -- and hence
every 2D projection -- exactly unchanged. So this can only fix the absolute
depth (the well-known weak-perspective scale ambiguity of monocular HMR
models), never the already-correct visualization/mask alignment.

The estimate is only applied when enough sensor samples are available and the
resulting ratio looks plausible; otherwise the model's own scale is kept.
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, Optional, Tuple

import numpy as np

from . import mhr_parts

# 穴位点 (6134/5776/7032/7401) 经 mhr_parts 标定全部落在 r_clavicle /
# l_clavicle 上；rho 只用这两组算才对穴位最准。
# 注意: c_spine 必须排除 -- 它是后背/脊柱段, 在坐姿前倾视角下投影到
# 前胸衣服褶皱+侧面遮挡区, ratio 中值只有 ~0.70 (实测), 会把 rho 往下拉
# ~10% (1638 帧: 混入 c_spine 时 rho=0.758, 去掉后 rho~0.84 才对齐 0.60m).
TORSO_PART_GROUPS = ("r_clavicle", "l_clavicle")

_TORSO_PART_LABELS_CACHE: Optional[np.ndarray] = None
_TORSO_PART_NAMES_CACHE: Optional[Tuple[str, ...]] = None


def _pinhole_from_cam_int(
    cam_int: Optional[np.ndarray],
    fallback_focal: Optional[float],
    image_shape: Tuple[int, int],
) -> Tuple[float, float, float, float]:
    """Resolve (fx, fy, cx, cy) for projecting camera-frame points to pixels.

    Prefers the real RGB camera intrinsics (``cam_int``). Falls back to the
    model's ``focal_length`` with the image centre only when no usable
    intrinsics are available.
    """
    height, width = image_shape
    try:
        k = np.asarray(cam_int, dtype=np.float64).reshape(3, 3)
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        if all(np.isfinite(v) for v in (fx, fy, cx, cy)) and fx > 1e-6 and fy > 1e-6:
            return fx, fy, cx, cy
    except (TypeError, ValueError):
        pass
    try:
        focal = float(np.asarray(fallback_focal).reshape(-1)[0])
    except (TypeError, ValueError):
        focal = float(width)
    if not np.isfinite(focal) or focal <= 1e-6:
        focal = float(width)
    return focal, focal, width / 2.0, height / 2.0


def _torso_vertex_mask(n_vertices: int) -> Optional[np.ndarray]:
    """Return bool mask (V,) for torso semantic vertices, else None.

    读 MHR rig 的 primary-skinning 分组 (mhr_parts.body_part_colors),
    只保留 r_clavicle / l_clavicle。失败 (asset 缺失、顶点数
    不对应) 时返回 None，调用方回退到几何 slab 门限。
    """
    global _TORSO_PART_LABELS_CACHE, _TORSO_PART_NAMES_CACHE
    try:
        if _TORSO_PART_LABELS_CACHE is None or _TORSO_PART_NAMES_CACHE is None:
            _, labels, group_names = mhr_parts.body_part_colors()
            _TORSO_PART_LABELS_CACHE = np.asarray(labels).reshape(-1)
            _TORSO_PART_NAMES_CACHE = tuple(group_names)
        labels = _TORSO_PART_LABELS_CACHE
        group_names = _TORSO_PART_NAMES_CACHE
        if labels.shape[0] != int(n_vertices):
            print(
                f"[depth] torso parts: label count {labels.shape[0]} != "
                f"mesh verts {int(n_vertices)} -- fallback to slab gate"
            )
            return None
        want = {g for g in TORSO_PART_GROUPS if g in group_names}
        if not want:
            print("[depth] torso parts: wanted groups missing -- fallback to slab gate")
            return None
        want_ids = [group_names.index(g) for g in want]
        idx = np.flatnonzero(np.isin(labels, want_ids))
        mask = np.zeros(int(n_vertices), dtype=bool)
        mask[idx] = True
        return mask
    except Exception as exc:  # asset 不可读时绝不让 rho 流程崩掉
        print(f"[depth] torso parts unavailable ({exc}) -- fallback to slab gate")
        return None


def _sample_depth_patches(
    depth_m: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    patch_radius: int = 2,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Sample per-pixel neighbourhood median + std from a depth map (metres).

    Returns ``(median, std)`` arrays aligned with ``u``/``v``; ``std`` is the
    std of the valid samples inside each patch (NaN where unusable). All
    inputs/outputs live in the RGB camera frame -- this is pure image-space
    sampling, no extrinsics involved.
    """
    pr = int(patch_radius) if patch_radius else 0
    height, width = depth_m.shape[:2]
    if pr <= 0:
        uu = np.clip(u, 0, width - 1)
        vv = np.clip(v, 0, height - 1)
        med = depth_m[vv, uu].astype(np.float32)
        return med, None
    uu = np.clip(u, 0, width - 1)
    vv = np.clip(v, 0, height - 1)
    pad = int(pr)
    padded = np.pad(depth_m, pad, mode="constant", constant_values=np.nan)
    uu_p = uu + pad
    vv_p = vv + pad
    ys, xs = np.mgrid[-pad : pad + 1, -pad : pad + 1].reshape(2, -1)
    neigh_u = np.clip(uu_p[:, None] + xs[None, :], 0, width + 2 * pad - 1)
    neigh_v = np.clip(vv_p[:, None] + ys[None, :], 0, height + 2 * pad - 1)
    neigh = padded[neigh_v, neigh_u]
    # 全 NaN patch (投影到深度空洞上) 时 nanmedian/nanstd 会报
    # "All-NaN slice" / "Degrees of freedom <= 0" RuntimeWarning -- 结果本
    # 就是 NaN、调用方会过滤掉, 这里压掉 warning 免得淹没 [depth] 日志.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(invalid="ignore"):
            valid_neigh = np.where(
                np.isfinite(neigh) & (neigh > 0.1) & (neigh < 10.0),
                neigh,
                np.nan,
            )
            med = np.nanmedian(valid_neigh, axis=1).astype(np.float32)
            std = np.nanstd(valid_neigh, axis=1)
    return med, std


def estimate_depth_scale(
    result: Dict[str, np.ndarray],
    depth_m: np.ndarray,
    person_mask: Optional[np.ndarray],
    faces: np.ndarray,
    image_shape: Tuple[int, int],
    cam_int: Optional[np.ndarray] = None,
    min_samples: int = 200,
    min_scale: float = 0.3,
    max_scale: float = 3.0,
    max_relative_spread: float = 0.5,
    patch_radius: int = 2,
    mask_erode_px: int = 5,
    patch_std_max: float = 0.03,
    mad_factor: float = 3.0,
    refine_shift: bool = True,
    shift_max: int = 8,
    torso_only: bool = True,
) -> Optional[float]:
    """Estimate the global depth scale ``rho`` that aligns the model's mesh
    with the sensor's depth map, without touching the 2D projection.

    Camera-frame only (no extrinsics): the model's camera-frame points
    (``pred_vertices + pred_cam_t``) are projected with the RGB intrinsics,
    the D2C-aligned depth pixels are sampled at the projected locations, and
    the residual pixel offset + global scale are estimated jointly. Returns
    the scale ``rho`` and records the estimated shift on the result dict
    (``result["depth_shift"]``) for logging.

    ``depth_m`` must be the D2C-aligned depth map (same HxW as the colour
    image), so its pixels already live in the RGB frame and are sampled
    directly at the projected ``(u, v)`` -- no ``depth_k`` unprojection is
    involved here.

    When ``person_mask`` is None (the 2D thread provides boxes/keypoints, not
    segmentation masks), every in-bounds z-buffered pixel is used instead of
    mask-gated ones -- still robust via the median + spread gate below.

    Returns:
        The scale ``rho``, or ``None`` if there are not enough usable samples
        or the estimate is not a plausible scale correction -- callers should
        keep the model's own scale in that case.
    """
    import cv2

    if depth_m is None:
        return None

    height, width = image_shape
    vertices = np.asarray(result["pred_vertices"], dtype=np.float64).reshape(-1, 3)
    cam_t = np.asarray(result["pred_cam_t"], dtype=np.float64).reshape(3)
    try:
        fallback_focal: Optional[float] = float(
            np.asarray(result["focal_length"]).reshape(-1)[0]
        )
    except (KeyError, TypeError, ValueError):
        fallback_focal = None
    fx, fy, cx, cy = _pinhole_from_cam_int(cam_int, fallback_focal, image_shape)
    points = vertices + cam_t
    z = points[:, 2]
    valid = np.isfinite(points).all(axis=1) & (z > 1e-4)
    if valid.sum() < 3:
        return None

    if person_mask is not None:
        mask = cv2.resize(
            np.asarray(person_mask, dtype=np.uint8), (width, height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        # 收缩 mask、避开人体边缘：D2C 有 3-8px 残差时，投影到轮廓上的点
        # 会采到背景深度（~2m vs 人体 ~0.5m），直接污染 rho。腐蚀掉边缘
        # 一圈后只在人体内部采样，残余错位不再翻转前景/背景。
        erode_px = int(mask_erode_px) if mask_erode_px else 0
        if erode_px > 0 and mask.any():
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1)
            )
            mask = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    else:
        mask = None
    if depth_m.shape[:2] != (height, width):
        return None

    # 相机系内联合估计：先估计 D2C 残差像素偏移 (dx, dy)，采样时补偿掉，
    # 再估计全局尺度 rho。借鉴 sam-3d-body-calibrated 的 ICP 思想，但只做
    # 平面内的整数平移（轻量、无需外参、输出仍是相机系）。
    shift = (0, 0)
    if refine_shift:
        try:
            est = estimate_depth_shift(
                result, depth_m, image_shape,
                cam_int=cam_int, max_shift=int(shift_max),
                patch_radius=int(patch_radius) if patch_radius else 2,
                min_samples=min_samples,
            )
        except Exception:
            est = None
        if est is not None:
            shift = (int(est[0]), int(est[1]))
    try:
        result["depth_shift"] = [int(shift[0]), int(shift[1])]
    except Exception:
        pass

    u = np.full(len(points), -1, dtype=np.int64)
    v = np.full(len(points), -1, dtype=np.int64)
    u[valid] = np.round(fx * points[valid, 0] / z[valid] + cx).astype(np.int64)
    v[valid] = np.round(fy * points[valid, 1] / z[valid] + cy).astype(np.int64)
    dx, dy = int(shift[0]), int(shift[1])
    if dx or dy:
        # 采样像素整体平移 = 补偿深度图相对 RGB 的残差错位
        u[valid] += dx
        v[valid] += dy
    in_bounds = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    inside_mask = in_bounds.copy()
    if mask is not None:
        inside_mask[in_bounds] &= mask[v[in_bounds], u[in_bounds]]

    candidate_indices = np.flatnonzero(inside_mask)
    n_pre_torso = int(candidate_indices.size)
    torso_mode = "off"
    if torso_only and candidate_indices.size > 0:
        # A 方案: 只用双侧锁骨语义分组算 rho. 单目模型对头颈/后背的深度
        # 估计整体偏深 (头颈 ratio 0.72~0.77, c_spine ~0.70, vs 锁骨区
        # 0.84~0.91), 全 mesh 中值会被它们往下拉 ~10% (0.60m 处约 5-7cm).
        # 穴位点 (经 mhr_parts 标定) 全部落在 r/l_clavicle 上, 用这两组
        # 定的 rho 对它们最准. 语义分组失败时回退到几何 slab (z P10 +0.30m).
        torso_vmask = _torso_vertex_mask(len(z))
        if torso_vmask is not None:
            torso_cand = candidate_indices[torso_vmask[candidate_indices]]
            if torso_cand.size >= min_samples:
                candidate_indices = torso_cand
                torso_mode = "parts(r/l_clavicle)"
            else:
                torso_mode = f"parts-too-few({int(torso_cand.size)}<{min_samples})"
        if torso_mode.startswith("parts-too-few") or torso_vmask is None:
            zc = z[candidate_indices]
            z_p10 = float(np.percentile(zc, 10))
            lo = z_p10 - 0.05
            hi = z_p10 + 0.30
            torso_keep = (zc >= lo) & (zc <= hi)
            if torso_keep.sum() >= min_samples:
                candidate_indices = candidate_indices[torso_keep]
            torso_mode = f"slab[z_p10={z_p10:.3f}]({lo:.3f},{hi:.3f})"
        print(
            f"[depth] torso gate: {torso_mode} "
            f"n {n_pre_torso} -> {int(candidate_indices.size)}"
        )
    if candidate_indices.size < min_samples:
        print(
            f"[depth] rho REJECTED (samples): candidates={int(candidate_indices.size)} "
            f"< min_samples={min_samples} -- keeping model scale"
        )
        return None

    # z-buffer: for each pixel keep only its nearest (smallest z) vertex, so
    # vertices on the mesh's far side never get compared against sensor depth
    # that was actually measured on the near side.
    pixel_ids = v[candidate_indices].astype(np.int64) * width + u[candidate_indices]
    order = np.argsort(z[candidate_indices])
    sorted_pixel_ids = pixel_ids[order]
    sorted_indices = candidate_indices[order]
    _, first_occurrence = np.unique(sorted_pixel_ids, return_index=True)
    nearest_indices = sorted_indices[first_occurrence]

    sensor_values, patch_std = _sample_depth_patches(
        depth_m, u[nearest_indices], v[nearest_indices],
        patch_radius=int(patch_radius) if patch_radius else 0,
    )
    if not (mask is None and patch_std_max and patch_std_max > 0):
        # 有 mask 时边缘已被腐蚀掉，不再用 std 门限
        patch_std = None
    sensor_valid = (
        np.isfinite(sensor_values) & (sensor_values > 0.1) & (sensor_values < 10.0)
    )
    if mask is None and patch_std is not None:
        # 无 mask 时只保留深度连续邻域的采样点
        sensor_valid &= np.isfinite(patch_std) & (patch_std <= float(patch_std_max))
    if sensor_valid.sum() < min_samples:
        return None

    model_z = z[nearest_indices][sensor_valid]
    sensor_z = sensor_values[sensor_valid].astype(np.float64)
    ratios = sensor_z / model_z
    if int(os.environ.get("DEPTH_DUMP_HIST", "0")) == 1:
        try:
            qs = np.percentile(ratios, [0, 5, 10, 25, 50, 75, 90, 95, 100])
            print(
                "[depth] ratio dist: "
                + " ".join(
                    f"P{q}={v:.4f}"
                    for q, v in zip([0, 5, 10, 25, 50, 75, 90, 95, 100], qs)
                )
                + f" n={ratios.size} model_z_med={float(np.median(model_z)):.4f}"
                f" sensor_z_med={float(np.median(sensor_z)):.4f}"
            )
            counts, edges = np.histogram(ratios, bins=np.arange(0.3, 3.0, 0.05))
            order = np.argsort(counts)[::-1][:6]
            print(
                "[depth] ratio hist top6: "
                + ", ".join(
                    f"{(edges[b] + edges[b + 1]) / 2:.3f}:{counts[b]}" for b in order
                )
            )
        except Exception as exc:
            print(f"[depth] hist dump failed: {exc}")
    # MAD 离群剔除：采到背景/遮挡的点 ratio 会偏离主体几个 sigma（如人体
    # 0.8 vs 背景 3.3），先按 |r - median| <= mad_factor * MAD 截断，再算
    # median + spread，避免单个离群点抬高 spread 导致整个 rho 被拒。
    # 注意: ratio 分布是双峰的 -- 躯干 0.81~0.93, 头颈 0.72~0.77, 全局 median
    # 落在两峰之间. 穴位全在躯干上, 且躯干是朝向相机的最大连续表面, 其 ratio
    # 应取**较高峰** (传感器近、模型远的方向一致). 用直方图找两个最高峰,
    # 取较高的那个当 rho0, 再做 MAD 截断. 单峰时退化为 median.
    rho0 = float(np.median(ratios))
    rho_hist = rho0
    if np.isfinite(rho0):
        try:
            hist_lo = max(float(min_scale), float(np.min(ratios)))
            hist_hi = min(float(max_scale), float(np.max(ratios)))
            if hist_hi > hist_lo:
                edges = np.arange(hist_lo, hist_hi + 0.02, 0.02)
                if edges.size >= 4:
                    counts, edges = np.histogram(ratios, bins=edges)
                    # 找两个最高的局部峰 (或全局 top2 bin), 取较高的 ratio.
                    # 注意: 必须跳过计数不足的 bin 而不是 break -- min_samples
                    # (默认 200) 大于某些 bin 的计数时, break 会让 top 永远
                    # 凑不够两个.
                    # 另: 双峰间距阈值必须 >= 0.08 -- 躯干 0.925 vs 头颈低峰
                    # 0.65~0.75 宽约 0.10, 旧阈值 0.04 会把低峰内部的两个
                    # 相邻 bin (0.675:1328 + 0.725:1252) 误判成"两个峰",
                    # 在看到真正的躯干峰 0.925:885 之前就提前 break,
                    # rho 被钉在 0.70~0.72. 0.08 强制 top2 必须是真正分开的
                    # 两个模态.
                    order = np.argsort(counts)[::-1]
                    top = []
                    for bi in order:
                        if counts[bi] < min_samples:
                            continue
                        center = float(edges[bi] + edges[bi + 1]) / 2.0
                        if all(abs(center - t) > 0.08 for t in top):
                            top.append(center)
                        if len(top) >= 2:
                            break
                    if len(top) >= 2:
                        rho_hist = max(top[0], top[1])
                    elif len(top) == 1:
                        rho_hist = top[0]
        except (ValueError, IndexError):
            rho_hist = rho0
    print(
        f"[depth] ratio peaks: hist={rho_hist:.4f} median={rho0:.4f} "
        f"n={int(np.isfinite(ratios).sum())}"
    )
    rho0 = rho_hist
    if np.isfinite(rho0):
        mad = float(np.median(np.abs(ratios - rho0)))
        if np.isfinite(mad) and mad > 1e-9:
            keep = np.abs(ratios - rho0) <= float(mad_factor) * mad
            if keep.sum() >= min_samples:
                ratios = ratios[keep]
    rho = float(np.median(ratios))
    n_used = int(np.isfinite(ratios).sum())

    if not np.isfinite(rho) or rho < min_scale or rho > max_scale:
        try:
            lo, hi = float(np.min(ratios)), float(np.max(ratios))
        except ValueError:
            lo = hi = float("nan")
        print(
            f"[depth] rho REJECTED (range): rho={rho:.4f} not in "
            f"[{min_scale},{max_scale}], n={n_used}, ratio_range=[{lo:.3f},{hi:.3f}], "
            f"shift=({shift[0]:+d},{shift[1]:+d}) -- keeping model scale"
        )
        return None

    # If the ratios are too spread out, the depth samples are probably
    # dominated by background/occlusion noise rather than a clean global
    # scale offset -- better to keep the model's own estimate than trust a
    # noisy correction.
    spread = float(np.median(np.abs(ratios - rho))) / rho
    if spread > max_relative_spread:
        print(
            f"[depth] rho REJECTED (spread): spread={spread:.3f} > {max_relative_spread} "
            f"(rho would be {rho:.4f}), n={n_used}, shift=({shift[0]:+d},{shift[1]:+d}) "
            f"-- keeping model scale"
        )
        return None

    if abs(rho - 1.0) > 0.35:
        print(
            f"[depth] WARNING: large correction rho={rho:.4f} "
            f"(n={n_used}, spread={spread:.3f}, shift=({shift[0]:+d},{shift[1]:+d})); "
            f"check D2C alignment / background leakage"
        )
    else:
        print(
            f"[depth] rho accepted: rho={rho:.4f} (n={n_used}, spread={spread:.3f}, "
            f"shift=({shift[0]:+d},{shift[1]:+d}))"
        )

    return rho


def estimate_depth_shift(
    result: Dict[str, np.ndarray],
    depth_m: np.ndarray,
    image_shape: Tuple[int, int],
    cam_int: Optional[np.ndarray] = None,
    max_shift: int = 8,
    patch_radius: int = 2,
    min_samples: int = 200,
) -> Optional[Tuple[int, int]]:
    """Estimate the residual D2C pixel offset ``(dx, dy)`` in the RGB frame.

    Camera-frame only: projects ``pred_vertices + pred_cam_t`` with the RGB
    intrinsics and searches the integer shift applied to the *sampled depth
    pixels* that minimises ``median(|sensor - model_z|)``. Positive dx/dy
    means the depth map must move right/down to match RGB. Returns ``None``
    when no shift is clearly better than (0, 0) -- callers then keep the
    unshifted sampling.

    Needs the full mesh (thousands of vertices): with only a handful of
    points the cost surface is noise and the search would lock onto a border.
    Requires at least 500 usable samples regardless of ``min_samples``.
    """
    if depth_m is None or depth_m.shape[:2] != image_shape:
        return None
    min_samples = max(int(min_samples), 500)
    height, width = image_shape
    vertices = np.asarray(result["pred_vertices"], dtype=np.float64).reshape(-1, 3)
    cam_t = np.asarray(result["pred_cam_t"], dtype=np.float64).reshape(3)
    try:
        fallback_focal: Optional[float] = float(
            np.asarray(result["focal_length"]).reshape(-1)[0]
        )
    except (KeyError, TypeError, ValueError):
        fallback_focal = None
    fx, fy, cx, cy = _pinhole_from_cam_int(cam_int, fallback_focal, image_shape)
    points = vertices + cam_t
    z = points[:, 2]
    valid = np.isfinite(points).all(axis=1) & (z > 1e-4)
    if valid.sum() < min_samples:
        return None
    u0 = np.round(fx * points[valid, 0] / z[valid] + cx).astype(np.int64)
    v0 = np.round(fy * points[valid, 1] / z[valid] + cy).astype(np.int64)
    z0 = z[valid]
    # z-buffer on the model side: one sample per pixel (nearest vertex).
    pixel_ids = v0.astype(np.int64) * width + u0.astype(np.int64)
    order = np.argsort(z0)
    _, first = np.unique(pixel_ids[order], return_index=True)
    sel = order[first]
    u0, v0, z0 = u0[sel], v0[sel], z0[sel]
    in_bounds0 = (u0 >= max_shift) & (u0 < width - max_shift) & \
        (v0 >= max_shift) & (v0 < height - max_shift)
    if in_bounds0.sum() < min_samples:
        return None
    u0, v0, z0 = u0[in_bounds0], v0[in_bounds0], z0[in_bounds0]

    def cost(dx: int, dy: int) -> float:
        med, _ = _sample_depth_patches(depth_m, u0 + dx, v0 + dy, patch_radius)
        ok = np.isfinite(med) & (med > 0.1) & (med < 10.0)
        if ok.sum() < min_samples:
            return float("inf")
        resid = np.abs(med[ok].astype(np.float64) - z0[ok])
        # MAD-trimmed median: robust to the foreground/background flips that
        # a few-pixel shift itself is trying to fix.
        c0 = float(np.median(resid))
        mad = float(np.median(np.abs(resid - c0)))
        if np.isfinite(mad) and mad > 1e-9:
            resid = resid[np.abs(resid - c0) <= 3.0 * mad]
        if len(resid) < min_samples:
            return float("inf")
        return float(np.median(resid))

    base = cost(0, 0)
    if not np.isfinite(base):
        return None
    best = (0, 0, base)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            if dx == 0 and dy == 0:
                continue
            c = cost(dx, dy)
            if c < best[2]:
                best = (dx, dy, c)
    dx, dy, c = best
    # Require a meaningful improvement, else keep (0, 0): shifting on noise
    # would just add jitter run to run. Also cap the correction: a real D2C
    # residual is a few px; a large "optimal" shift means the cost surface
    # was dominated by foreground/background flips, not a true offset.
    if (dx == 0 and dy == 0) or c >= base * 0.95:
        return None
    if abs(dx) + abs(dy) > 6:
        return None
    return (int(dx), int(dy))


def _ray_surface_z(points: np.ndarray, faces: np.ndarray, ray: np.ndarray) -> Optional[float]:
    """Nearest positive ray/triangle intersection (camera ray has z=1)."""
    triangles = points[np.asarray(faces, dtype=np.int64).reshape(-1, 3)]
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    h = np.cross(ray, e2)
    det = np.einsum("ij,ij->i", e1, h)
    valid = np.isfinite(triangles).all(axis=(1, 2)) & (np.abs(det) > 1e-10)
    inv = np.zeros_like(det)
    inv[valid] = 1.0 / det[valid]
    s = -a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv * (q @ ray)
    z = inv * np.einsum("ij,ij->i", e2, q)
    valid &= (u >= 0) & (v >= 0) & (u + v <= 1) & (z > 0)
    return float(z[valid].min()) if valid.any() else None


def calibrate_shoulders(
    entry: Dict[str, np.ndarray],
    keypoints_2d: np.ndarray,
    depth_m: np.ndarray,
    faces: np.ndarray,
    cam_int: np.ndarray,
) -> Optional[float]:
    """Estimate absolute scale directly from both shoulder surface depths.

    No XY translation or prior blending: uniform scaling preserves projection.
    The two shoulder ratios must agree; the regional estimator is only a fallback.
    """
    def reject(reason: str) -> None:
        print(f"[depth] shoulders unavailable: {reason}; fallback to regional rho")

    observed = np.asarray(keypoints_2d, dtype=np.float64)
    joints = np.asarray(entry.get("pred_keypoints_3d"), dtype=np.float64)
    if (observed.ndim != 2 or observed.shape[0] < 7 or observed.shape[1] < 3
            or joints.ndim != 2 or joints.shape[0] < 7 or joints.shape[1] != 3):
        reject("missing shoulder keypoints")
        return None
    observed = observed[[5, 6], :3]
    if not np.isfinite(observed).all() or np.any(observed[:, 2] < 0.65):
        reject("low confidence")
        return None
    xy = observed[:, :2]
    width_px = float(np.linalg.norm(xy[0] - xy[1]))
    if width_px < 20:
        reject("shoulders too close in image")
        return None
    fx, fy, cx, cy = _pinhole_from_cam_int(cam_int, None, depth_m.shape[:2])
    cam_t = np.asarray(entry["pred_cam_t"], dtype=np.float64).reshape(3)
    shoulders = joints[[5, 6]] + cam_t
    if not np.isfinite(shoulders).all() or np.any(shoulders[:, 2] <= 0):
        reject("invalid model shoulders")
        return None
    projected = shoulders[:, :2] / shoulders[:, 2:3] * [fx, fy] + [cx, cy]
    # Only an association gate, not an XY correction. Scale cannot fix this error.
    if np.max(np.linalg.norm(projected - xy, axis=1)) > max(15.0, 0.1 * width_px):
        reject("2D shoulder correspondence mismatch")
        return None
    points = np.asarray(entry["pred_vertices"], dtype=np.float64) + cam_t
    ratios, sensor_depths, model_depths = [], [], []
    height, width = depth_m.shape[:2]
    for i, (x, y) in enumerate(np.rint(xy).astype(int)):
        if x < 3 or x >= width - 3 or y < 3 or y >= height - 3:
            reject("depth patch outside image")
            return None
        patch = depth_m[y - 3:y + 4, x - 3:x + 4]
        valid = np.isfinite(patch) & (patch > 0.1) & (patch < 10.0)
        if valid.mean() < 0.6:
            reject("insufficient valid depth")
            return None
        values = patch[valid]
        # Robust spread tolerates isolated depth outliers, but rejects mixed edges.
        if np.percentile(values, 90) - np.percentile(values, 10) > 0.06:
            reject("depth discontinuity")
            return None
        # Sample model surface at its own semantic shoulder projection. This
        # avoids a small RGB mismatch making the ray miss a silhouette entirely.
        ray = shoulders[i] / shoulders[i, 2]
        surface_z = _ray_surface_z(points, faces, ray)
        if surface_z is None or abs(surface_z / shoulders[i, 2] - 1.0) > 0.2:
            reject("shoulder surface missing or occluded")
            return None
        sensor_z = float(np.median(values))
        ratios.append(sensor_z / surface_z)
        sensor_depths.append(sensor_z)
        model_depths.append(surface_z)
    rho = float(np.average(ratios, weights=observed[:, 2]))
    if not np.isfinite(rho) or not 0.1 <= rho <= 10.0:
        reject(f"implausible absolute scale {rho:.4f}")
        return None
    residual = np.abs(np.asarray(model_depths) * rho - sensor_depths)
    if abs(ratios[0] - ratios[1]) / rho > 0.1 or np.max(residual) > 0.03:
        reject(f"bilateral depth inconsistency: ratios={ratios}, residual_m={residual.tolist()}")
        return None
    print(f"[depth] shoulders accepted: rho={rho:.4f} "
          f"sensor_z_m={sensor_depths} model_surface_z_m={model_depths} "
          f"residual_m={residual.tolist()}")
    return rho


def apply_depth_scale(entry: Dict[str, np.ndarray], rho: float) -> None:
    """Scale every camera-frame quantity by ``rho`` (2D projection unchanged)."""
    entry["pred_vertices"] = (
        np.asarray(entry["pred_vertices"], dtype=np.float32) * rho
    )
    entry["pred_cam_t"] = np.asarray(entry["pred_cam_t"], dtype=np.float32) * rho
    if "pred_keypoints_3d" in entry:
        entry["pred_keypoints_3d"] = (
            np.asarray(entry["pred_keypoints_3d"], dtype=np.float32) * rho
        )
    entry["depth_scale"] = float(rho)
