# coding: utf-8

"""
3D Vertebral Straightening Pipeline
-----------------------------------
Pipeline stages:
1) Straighten CT + label volume along the spine centerline curve (from JSON).
2) Depedicle (remove posterior pedicle region) using the original midline heuristic.
3) Crop a fixed-size 3D volume per vertebra and generate a 2D bbox mask volume.

Key design goals:
- Training default: consistent output arrays across patients, independent of input orientation.
- Optional legacy mode: reproduce old behavior (use old get_local_basis).
- Optional RAS export mode: create a true RAS-oriented NIfTI by permuting/flipping data (no interpolation).

Important terms:
- straight_shape: the cross-section sampling size during straightening (AP x LR). Larger keeps more context but costs memory.
- crop_size: the final per-vertebra output array size in straightened space (T x AP x LR).
  T is along the curve direction (roughly superior-inferior), AP is anterior-posterior, LR is left-right.

Notes:
- Straightening is a resampling step (interpolation). This script does not add any extra resampling.
- Input CT, label, and JSON coordinates must be in the same voxel index space.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# stdlib
import argparse
import concurrent.futures
import json
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# third-party
import cv2
import nibabel as nib
import nibabel.orientations as nio
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import distance_transform_edt

# local
from .curve import Interpolator, resolve_interp_backend, resolve_interp_batch_size

import logging
logger = logging.getLogger(__name__)


# -----------------------------
# Small utilities
# -----------------------------
def normalize_vector(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    if n < eps:
        return np.zeros_like(v)
    return v / n


def normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return x / norms


def project_onto_plane(ref: np.ndarray, normal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    ref = np.asarray(ref, dtype=np.float32)
    normal = normalize_vector(normal, eps=eps)
    out = ref - float(np.dot(ref, normal)) * normal
    return normalize_vector(out, eps=eps)


def apply_linear_3x3(mat: np.ndarray, vecs: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    vecs = np.asarray(vecs, dtype=np.float32)
    return np.stack([
        vecs[..., 0] * mat[0, 0] + vecs[..., 1] * mat[0, 1] + vecs[..., 2] * mat[0, 2],
        vecs[..., 0] * mat[1, 0] + vecs[..., 1] * mat[1, 1] + vecs[..., 2] * mat[1, 2],
        vecs[..., 0] * mat[2, 0] + vecs[..., 1] * mat[2, 1] + vecs[..., 2] * mat[2, 2],
    ], axis=-1)


def compute_label_anchor(mask: np.ndarray,
                         zooms: np.ndarray,
                         mode: str = "centroid") -> Optional[np.ndarray]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None

    coords = coords.astype(np.float32, copy=False)
    if mode == "centroid":
        return coords.mean(axis=0)

    dist = distance_transform_edt(mask, sampling=zooms)
    vals = dist[mask]
    if vals.size == 0:
        return coords.mean(axis=0)

    max_dist = float(np.max(vals))
    if mode == "body":
        if max_dist > 0.0:
            thresh = max(0.45 * max_dist, float(np.percentile(vals, 70.0)))
            core = np.argwhere(mask & (dist >= thresh))
            if core.shape[0] >= 20:
                return core.astype(np.float32, copy=False).mean(axis=0)

    weights = np.maximum(vals.astype(np.float32, copy=False), 1e-3) ** 2.0
    return np.average(coords, axis=0, weights=weights)


def smooth_curve_points(curve_vox: np.ndarray, zooms: np.ndarray, smooth_mm: float) -> np.ndarray:
    curve_vox = np.asarray(curve_vox, dtype=np.float32)
    if float(smooth_mm) <= 0 or curve_vox.shape[0] < 4:
        return curve_vox

    zooms = np.asarray(zooms, dtype=np.float32)
    safe_zooms = np.maximum(zooms, 1e-6)
    curve_spatial = curve_vox * safe_zooms[None, :]

    d = np.linalg.norm(np.diff(curve_spatial, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if float(s[-1]) < 1e-3:
        return curve_vox

    k = min(3, curve_spatial.shape[0] - 1)
    smoothing = float(curve_spatial.shape[0]) * float(smooth_mm) ** 2.0

    try:
        splines = [
            UnivariateSpline(s, curve_spatial[:, dim], k=k, s=smoothing)
            for dim in range(curve_spatial.shape[1])
        ]
        smooth_spatial = np.stack([sp(s) for sp in splines], axis=1).astype(np.float32, copy=False)
        smooth_spatial[0] = curve_spatial[0]
        smooth_spatial[-1] = curve_spatial[-1]
        return (smooth_spatial / safe_zooms[None, :]).astype(np.float32, copy=False)
    except Exception as e:
        logger.warning(f"Curve smoothing failed, using unsmoothed anchors: {e}")
        return curve_vox


def voxel_to_world_points(affine: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    aff = np.asarray(affine, dtype=np.float64)
    pts = np.asarray(ijk, dtype=np.float64)
    return np.stack([
        pts[:, 0] * aff[0, 0] + pts[:, 1] * aff[0, 1] + pts[:, 2] * aff[0, 2] + aff[0, 3],
        pts[:, 0] * aff[1, 0] + pts[:, 1] * aff[1, 1] + pts[:, 2] * aff[1, 2] + aff[1, 3],
        pts[:, 0] * aff[2, 0] + pts[:, 1] * aff[2, 1] + pts[:, 2] * aff[2, 2] + aff[2, 3],
    ], axis=1)


def world_to_voxel_points(inv_affine: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    aff = np.asarray(inv_affine, dtype=np.float64)
    pts = np.asarray(xyz, dtype=np.float64)
    return np.stack([
        pts[:, 0] * aff[0, 0] + pts[:, 1] * aff[0, 1] + pts[:, 2] * aff[0, 2] + aff[0, 3],
        pts[:, 0] * aff[1, 0] + pts[:, 1] * aff[1, 1] + pts[:, 2] * aff[1, 2] + aff[1, 3],
        pts[:, 0] * aff[2, 0] + pts[:, 1] * aff[2, 1] + pts[:, 2] * aff[2, 2] + aff[2, 3],
    ], axis=1)


def invert_affine_4x4(affine: np.ndarray) -> np.ndarray:
    aff = np.asarray(affine, dtype=np.float64)
    m = aff[:3, :3]
    det = (
        m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1])
        - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
        + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0])
    )
    if abs(float(det)) < 1e-12:
        raise ValueError("Affine is not invertible.")

    inv_m = np.array([
        [
            (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) / det,
            (m[0, 2] * m[2, 1] - m[0, 1] * m[2, 2]) / det,
            (m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1]) / det,
        ],
        [
            (m[1, 2] * m[2, 0] - m[1, 0] * m[2, 2]) / det,
            (m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0]) / det,
            (m[0, 2] * m[1, 0] - m[0, 0] * m[1, 2]) / det,
        ],
        [
            (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]) / det,
            (m[0, 1] * m[2, 0] - m[0, 0] * m[2, 1]) / det,
            (m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) / det,
        ],
    ], dtype=np.float64)

    t = aff[:3, 3]
    inv_t = -np.array([
        inv_m[0, 0] * t[0] + inv_m[0, 1] * t[1] + inv_m[0, 2] * t[2],
        inv_m[1, 0] * t[0] + inv_m[1, 1] * t[1] + inv_m[1, 2] * t[2],
        inv_m[2, 0] * t[0] + inv_m[2, 1] * t[1] + inv_m[2, 2] * t[2],
    ], dtype=np.float64)

    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = inv_m
    out[:3, 3] = inv_t
    return out


def deduplicate_curve_points(points_world: np.ndarray, min_dist_mm: float = 0.5) -> np.ndarray:
    points_world = np.asarray(points_world, dtype=np.float64)
    if points_world.shape[0] == 0:
        return points_world
    out = [points_world[0]]
    for p in points_world[1:]:
        if float(np.linalg.norm(p - out[-1])) >= float(min_dist_mm):
            out.append(p)
    return np.asarray(out, dtype=np.float64)


def orient_points_inferior_to_superior(points_world: np.ndarray) -> Tuple[np.ndarray, bool]:
    points_world = np.asarray(points_world, dtype=np.float64)
    if points_world.shape[0] < 2:
        return points_world, False
    if float(points_world[0, 2]) > float(points_world[-1, 2]):
        return points_world[::-1].copy(), True
    return points_world, False


def fit_robust_smoothing_spline_points(points_world: np.ndarray,
                                       smooth_mm: float,
                                       reject_outliers: bool = False) -> Tuple[np.ndarray, Tuple[UnivariateSpline, UnivariateSpline, UnivariateSpline], np.ndarray]:
    points_world = deduplicate_curve_points(np.asarray(points_world, dtype=np.float64))
    if points_world.shape[0] < 3:
        raise ValueError("Need at least 3 distinct seed points.")

    d = np.linalg.norm(np.diff(points_world, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    if float(s[-1]) < 1e-3:
        raise ValueError("Centerline has near-zero length.")

    k = min(3, points_world.shape[0] - 1)
    smoothing = 0.0 if float(smooth_mm) <= 0.0 else float(points_world.shape[0]) * (float(smooth_mm) ** 2.0)
    weights = np.ones(points_world.shape[0], dtype=np.float64)
    fixed = np.zeros(points_world.shape[0], dtype=bool)
    fixed[0] = True
    fixed[-1] = True
    if points_world.shape[0] >= 4:
        fixed[1] = True
        fixed[-2] = True

    keep_mask = np.ones(points_world.shape[0], dtype=bool)
    if not bool(reject_outliers):
        sx = UnivariateSpline(s, points_world[:, 0], w=weights, k=k, s=smoothing)
        sy = UnivariateSpline(s, points_world[:, 1], w=weights, k=k, s=smoothing)
        sz = UnivariateSpline(s, points_world[:, 2], w=weights, k=k, s=smoothing)
        return s, (sx, sy, sz), keep_mask

    splines = None
    for _ in range(3):
        sx = UnivariateSpline(s[keep_mask], points_world[keep_mask, 0], w=weights[keep_mask], k=k, s=smoothing)
        sy = UnivariateSpline(s[keep_mask], points_world[keep_mask, 1], w=weights[keep_mask], k=k, s=smoothing)
        sz = UnivariateSpline(s[keep_mask], points_world[keep_mask, 2], w=weights[keep_mask], k=k, s=smoothing)
        splines = (sx, sy, sz)

        fit = np.stack([sx(s), sy(s), sz(s)], axis=1)
        resid = np.linalg.norm(fit - points_world, axis=1)
        med = float(np.median(resid))
        mad = float(np.median(np.abs(resid - med))) + 1e-6
        scale = 1.4826 * mad + 1e-6
        keep_mask = (resid <= med + 3.5 * scale) | fixed
        if int(np.sum(keep_mask)) < max(3, k + 1):
            keep_mask[:] = True
            break
        weights = 1.0 / np.maximum(resid, scale)
        weights = np.clip(weights, 0.2, 5.0)
        weights[fixed] = 5.0

    assert splines is not None
    return s, splines, keep_mask


def sample_spline_points(splines: Tuple[UnivariateSpline, UnivariateSpline, UnivariateSpline],
                         total_length: float,
                         step_mm: float) -> Tuple[np.ndarray, np.ndarray]:
    sx, sy, sz = splines
    step_mm = float(step_mm)
    if step_mm <= 0.0:
        raise ValueError("step_mm must be positive")
    s_new = np.arange(0.0, float(total_length) + 0.5 * step_mm, step_mm, dtype=np.float64)
    pts = np.stack([sx(s_new), sy(s_new), sz(s_new)], axis=1)
    return s_new, pts


def fit_centerline_curve_world(curve_vox: np.ndarray,
                               affine: np.ndarray,
                               sample_step_mm: float,
                               smooth_mm: float,
                               reject_outliers: bool = False,
                               seed_labels: Optional[List[int]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    curve_vox = np.asarray(curve_vox, dtype=np.float32)
    meta: Dict[str, Any] = {
        "mode": "labels_distance",
        "seed_point_count": int(curve_vox.shape[0]),
        "used_robust_world_spline": False,
        "sample_step_mm": float(sample_step_mm),
        "smooth_mm": float(smooth_mm),
        "outlier_rejection_enabled": bool(reject_outliers),
    }
    if curve_vox.shape[0] < 3:
        return curve_vox, meta

    try:
        pts_world = voxel_to_world_points(affine, curve_vox.astype(np.float64, copy=False))
        pts_world, reversed_for_superior = orient_points_inferior_to_superior(pts_world)
        oriented_labels = [int(x) for x in seed_labels] if seed_labels is not None else None
        if oriented_labels is not None and reversed_for_superior:
            oriented_labels = list(reversed(oriented_labels))
        s_seed, splines, keep_mask = fit_robust_smoothing_spline_points(
            pts_world,
            smooth_mm=float(smooth_mm),
            reject_outliers=bool(reject_outliers),
        )
        _, curve_world = sample_spline_points(
            splines,
            total_length=float(s_seed[-1]),
            step_mm=max(0.5, float(sample_step_mm)),
        )
        curve_vox_dense = world_to_voxel_points(invert_affine_4x4(affine), curve_world)
        if oriented_labels is not None and len(oriented_labels) != len(keep_mask):
            oriented_labels = None
        meta.update({
            "used_robust_world_spline": True,
            "seed_points_reversed_for_superior_axis": bool(reversed_for_superior),
            "robust_fit_keep_mask": keep_mask.astype(int).tolist(),
            "oriented_seed_labels": oriented_labels,
            "excluded_seed_labels": (
                [int(oriented_labels[i]) for i, keep in enumerate(keep_mask) if not bool(keep)]
                if oriented_labels is not None else None
            ),
            "sampled_point_count": int(curve_vox_dense.shape[0]),
        })
        return curve_vox_dense.astype(np.float32, copy=False), meta
    except Exception as e:
        logger.warning(f"labels_distance world-spline fit failed, falling back to direct anchors: {e}")
        meta["fit_error"] = str(e)
        return curve_vox, meta


def compute_label_counts(label_data: np.ndarray) -> Dict[int, int]:
    return {
        int(lab): int(np.sum(label_data == lab))
        for lab in np.unique(label_data)
        if int(lab) != 0
    }


def compute_label_bboxes(label_data: np.ndarray) -> Dict[int, Dict[str, np.ndarray]]:
    boxes: Dict[int, Dict[str, np.ndarray]] = {}
    for lab in np.unique(label_data):
        lab = int(lab)
        if lab == 0:
            continue
        coords = np.argwhere(label_data == lab)
        if coords.size == 0:
            continue
        boxes[lab] = {
            "min": coords.min(axis=0).astype(np.int32, copy=False),
            "max": coords.max(axis=0).astype(np.int32, copy=False),
        }
    return boxes


def centered_crop_start(center: float, size: int, source_len: int) -> int:
    """Return the crop window start that places `center` in the middle of the output.

    When the source is *smaller* than the requested crop (source_len <= size) the
    output canvas is larger than the source, so the source will be zero-padded.
    In that case we ignore the vertebra centroid entirely and instead center the
    **whole source volume** symmetrically inside the canvas:

        start = -(size - source_len) // 2   (produces a negative offset)

    extract_3d_volume_from_start handles negative starts by zero-padding the
    leading edge, which is the correct behavior.

    When source_len > size (normal case) the start is clamped into [0, source_len-size]
    so the window stays within the source.
    """
    size = int(size)
    source_len = int(source_len)
    if source_len <= size:
        # Whole-volume centering: ignore vertebra center, pad both ends equally.
        return -((size - source_len) // 2)
    start = int(np.round(center)) - size // 2
    return int(clamp(start, 0, source_len - size))


def adjust_start_to_cover_box(base_start: int,
                              size: int,
                              source_len: int,
                              box_min: int,
                              box_max: int) -> int:
    size = int(size)
    source_len = int(source_len)
    base_start = int(base_start)
    box_min = int(box_min)
    box_max = int(box_max)

    if source_len <= size:
        return base_start

    max_start = max(0, source_len - size)
    base_start = int(clamp(base_start, 0, max_start))
    box_size = int(box_max - box_min + 1)
    if box_size > size:
        return base_start

    low = max(0, box_max - size + 1)
    high = min(max_start, box_min)
    if low > high:
        return base_start
    return int(clamp(base_start, low, high))


def labels_intersecting_t_window(label_bboxes: Dict[int, Dict[str, np.ndarray]],
                                 t_start: int,
                                 t_size: int) -> Tuple[List[int], List[int]]:
    t_end = int(t_start + t_size - 1)
    fully_inside: List[int] = []
    partial: List[int] = []

    for lab, bbox in label_bboxes.items():
        bmin = int(bbox["min"][0])
        bmax = int(bbox["max"][0])
        overlaps = not (bmax < t_start or bmin > t_end)
        if not overlaps:
            continue
        if bmin >= t_start and bmax <= t_end:
            fully_inside.append(int(lab))
        else:
            partial.append(int(lab))
    return fully_inside, partial


def optimize_t_crop_start(base_start: int,
                          t_size: int,
                          source_len: int,
                          label_bboxes: Dict[int, Dict[str, np.ndarray]],
                          label_counts: Dict[int, int],
                          target_lab: Optional[int] = None) -> int:
    if source_len <= t_size or not label_bboxes:
        return int(base_start)

    max_start = max(0, int(source_len - t_size))
    base_start = int(clamp(base_start, 0, max_start))
    candidate_starts = {base_start, 0, max_start}

    target_low = None
    target_high = None
    if target_lab is not None and int(target_lab) in label_bboxes:
        tb = label_bboxes[int(target_lab)]
        tmin = int(tb["min"][0])
        tmax = int(tb["max"][0])
        if (tmax - tmin + 1) <= int(t_size):
            target_low = max(0, tmax - t_size + 1)
            target_high = min(max_start, tmin)
            candidate_starts.add(int(target_low))
            candidate_starts.add(int(target_high))

    for bbox in label_bboxes.values():
        bmin = int(bbox["min"][0])
        bmax = int(bbox["max"][0])
        candidate_starts.add(int(clamp(bmin, 0, max_start)))
        candidate_starts.add(int(clamp(bmax - t_size + 1, 0, max_start)))
        if (bmax - bmin + 1) <= int(t_size):
            low = max(0, bmax - t_size + 1)
            high = min(max_start, bmin)
            candidate_starts.add(int((low + high) // 2))

    best_start = base_start
    best_score = None

    for start in sorted(candidate_starts):
        start = int(clamp(start, 0, max_start))
        if target_low is not None and target_high is not None and not (target_low <= start <= target_high):
            continue

        fully_inside, partial = labels_intersecting_t_window(label_bboxes, start, t_size)
        score = (
            1 if (target_lab is None or int(target_lab) in fully_inside) else 0,
            len(fully_inside),
            int(sum(label_counts.get(int(lab), 0) for lab in fully_inside)),
            -len(partial),
            -abs(start - base_start),
        )
        if best_score is None or score > best_score:
            best_score = score
            best_start = start

    return int(best_start)


def plan_smart_crop_starts(center_t_ap_lr,
                           size_t_ap_lr,
                           source_shape_t_ap_lr,
                           label_bboxes: Dict[int, Dict[str, np.ndarray]],
                           label_counts: Dict[int, int],
                           target_lab: Optional[int] = None,
                           optimize_t_neighbors: bool = True) -> Tuple[Tuple[int, int, int], Dict[str, Any]]:
    center = np.asarray(center_t_ap_lr, dtype=np.float32)
    size = np.asarray(size_t_ap_lr, dtype=np.int32)
    source_shape = np.asarray(source_shape_t_ap_lr, dtype=np.int32)

    base_starts = [
        centered_crop_start(float(center[axis]), int(size[axis]), int(source_shape[axis]))
        for axis in range(3)
    ]
    starts = list(base_starts)

    if target_lab is not None and int(target_lab) in label_bboxes:
        bbox = label_bboxes[int(target_lab)]
        for axis in range(3):
            starts[axis] = adjust_start_to_cover_box(
                base_start=starts[axis],
                size=int(size[axis]),
                source_len=int(source_shape[axis]),
                box_min=int(bbox["min"][axis]),
                box_max=int(bbox["max"][axis]),
            )

    if optimize_t_neighbors:
        starts[0] = optimize_t_crop_start(
            base_start=starts[0],
            t_size=int(size[0]),
            source_len=int(source_shape[0]),
            label_bboxes=label_bboxes,
            label_counts=label_counts,
            target_lab=target_lab,
        )

    meta = {
        "strategy": "smart",
        "base_start_t_ap_lr": [int(x) for x in base_starts],
        "selected_start_t_ap_lr": [int(x) for x in starts],
        "shift_from_centered_t_ap_lr": [int(starts[i] - base_starts[i]) for i in range(3)],
        "optimized_t_neighbors": bool(optimize_t_neighbors),
        "target_label": None if target_lab is None else int(target_lab),
    }
    return (int(starts[0]), int(starts[1]), int(starts[2])), meta


def format_issue(issue: Dict[str, Any]) -> str:
    code = str(issue.get("code", "issue"))
    metric = issue.get("metric")
    value = issue.get("value")
    threshold = issue.get("threshold")
    detail = issue.get("detail")

    parts = [code]
    if metric is not None:
        parts.append(str(metric))
    if value is not None:
        if isinstance(value, float):
            parts.append(f"value={value:.4f}")
        else:
            parts.append(f"value={value}")
    if threshold is not None:
        if isinstance(threshold, float):
            parts.append(f"threshold={threshold:.4f}")
        else:
            parts.append(f"threshold={threshold}")
    if detail:
        parts.append(str(detail))
    return " ".join(parts)


def record_issue(container: List[Dict[str, Any]],
                 code: str,
                 severity: str,
                 metric: Optional[str] = None,
                 value: Optional[Any] = None,
                 threshold: Optional[Any] = None,
                 detail: Optional[str] = None) -> None:
    container.append({
        "code": str(code),
        "severity": str(severity),
        "metric": metric,
        "value": value,
        "threshold": threshold,
        "detail": detail,
    })


def qa_warn_crop(vol_lbl, lab, basename,
                 center_tol_frac=0.25,
                 border_touch_frac=0.02):
    # vol_lbl shape: (T, AP, LR)
    m = (vol_lbl == lab)
    if not np.any(m):
        logger.warning(f"{basename} L{lab}: QA mask_missing_in_crop")
        return

    coords = np.argwhere(m)  # (t, ap, lr)
    c = coords.mean(axis=0)  # centroid in crop coordinates

    dt, dap, dlr = vol_lbl.shape
    ideal = np.array([dt / 2.0, dap / 2.0, dlr / 2.0], dtype=np.float32)
    delta = c - ideal

    msgs = []

    # Off-center checks in AP and LR only (these are the "left/right" and "front/back" drift)
    if abs(delta[1]) > center_tol_frac * dap:
        msgs.append(f"AP_offcenter {delta[1]:.1f}px")
    if abs(delta[2]) > center_tol_frac * dlr:
        msgs.append(f"LR_offcenter {delta[2]:.1f}px")

    # Border touch rate in AP/LR (bulging / crop too tight)
    ap = coords[:, 1]
    lr = coords[:, 2]
    touch = np.mean((ap <= 1) | (ap >= dap - 2) | (lr <= 1) | (lr >= dlr - 2))
    if touch > border_touch_frac:
        msgs.append(f"border_touch {touch * 100.0:.1f}%")

    if msgs:
        logger.warning(f"{basename} L{lab}: QA " + "; ".join(msgs))


def qa_warn_local_coords(c_local, ap, lr, basename, lab, margin=2.0):
    # global_to_local returns (t_mm, ap, lr) because shape_for_lib=(ap, lr).
    if c_local is None or len(c_local) < 3:
        logger.warning(f"{basename} L{lab}: QA_FAST bad_c_local {c_local}")
        return

    ap_c = float(c_local[1])
    lr_c = float(c_local[2])

    msgs = []

    # Allow a small margin because interpolation centers can be slightly outside due to rounding/extension
    if ap_c < -margin or ap_c > (ap - 1 + margin):
        msgs.append(f"ap_center_out_of_range ap={ap_c:.2f} expected[0,{ap - 1}]")
    if lr_c < -margin or lr_c > (lr - 1 + margin):
        msgs.append(f"lr_center_out_of_range lr={lr_c:.2f} expected[0,{lr - 1}]")

    # Heuristic to detect an AP/LR swap bug
    ap_in = (-margin <= ap_c <= (ap - 1 + margin))
    lr_in = (-margin <= lr_c <= (lr - 1 + margin))

    ap_if_swapped = (-margin <= lr_c <= (ap - 1 + margin))
    lr_if_swapped = (-margin <= ap_c <= (lr - 1 + margin))

    if (not ap_in and lr_in and ap_if_swapped) or (not lr_in and ap_in and lr_if_swapped):
        msgs.append("possible_ap_lr_swap")

    if msgs:
        logger.warning(f"{basename} L{lab}: QA_FAST local_coords " + "; ".join(msgs))



def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def window_ct(img: np.ndarray, win_min: float, win_max: float) -> np.ndarray:
    img = np.clip(img, win_min, win_max)
    img = 255.0 * (img - win_min) / (win_max - win_min)
    return np.clip(img, 0, 255).astype(np.float32, copy=False)


def denormalize_windowed_ct(img_norm: np.ndarray, win_min: float, win_max: float) -> np.ndarray:
    img_norm = np.clip(np.asarray(img_norm, dtype=np.float32), 0.0, 255.0)
    img_hu = float(win_min) + (img_norm / 255.0) * float(win_max - win_min)
    return np.clip(img_hu, float(win_min), float(win_max)).astype(np.float32, copy=False)


def extend_curve(curve: np.ndarray, extension_length: float, min_bounds, max_bounds) -> np.ndarray:
    if len(curve) < 2:
        return curve

    d_end = curve[-1] - curve[-2]
    d_end = d_end / (np.linalg.norm(d_end) + 1e-8)
    new_end = curve[-1] + d_end * extension_length
    new_end = np.array([clamp(new_end[i], min_bounds[i], max_bounds[i]) for i in range(3)], dtype=np.float32)

    d_start = curve[0] - curve[1]
    d_start = d_start / (np.linalg.norm(d_start) + 1e-8)
    new_start = curve[0] + d_start * extension_length
    new_start = np.array([clamp(new_start[i], min_bounds[i], max_bounds[i]) for i in range(3)], dtype=np.float32)

    return np.vstack([new_start, curve, new_end]).astype(np.float32, copy=False)


def infer_lr_axis_from_affine(affine: np.ndarray) -> int:
    axcodes = nio.aff2axcodes(affine)
    for i, c in enumerate(axcodes):
        if c in ("L", "R"):
            return i
    return 0


def maybe_reverse_curve_for_superior(curve_vox: np.ndarray, ct_affine: np.ndarray) -> np.ndarray:
    """
    Make curve direction consistent: output axis0 (T) increases toward +S in world.
    If the curve points are reversed, flip them.
    """
    p0 = np.append(curve_vox[0], 1.0)
    p1 = np.append(curve_vox[-1], 1.0)
    w0 = ct_affine @ p0
    w1 = ct_affine @ p1
    if float(w1[2] - w0[2]) < 0:
        return curve_vox[::-1].copy()
    return curve_vox


# -----------------------------
# Basis functions
# -----------------------------

def get_local_basis_legacy(grad, *args):
    """
    Original hard-coded basis:
    Uses [0,2] plane and kills axis 1 component.
    This requires input data that already match that convention.
    """
    grad = grad / np.linalg.norm(grad, axis=1, keepdims=True)
    sagittal = grad[:, [0, 2]]
    second = sagittal[:, ::-1] * [1, -1]
    dets = np.linalg.det(np.stack([sagittal, second], -1))
    second = second * dets[:, None]
    second = second / np.linalg.norm(second, axis=1, keepdims=True)
    second = np.insert(second, 1, np.zeros_like(second[:, 0]), axis=1)
    third = np.cross(second, grad)
    third = third / (np.linalg.norm(third, axis=1, keepdims=True) + 1e-8)
    return np.stack([grad, second, third], -1)


def make_get_local_basis_auto(lr_axis: int):
    """
    Auto basis:
    - Choose sagittal plane = axes excluding LR axis.
    - second is orthogonal to grad in sagittal plane (typically AP).
    - third = cross(second, grad) (typically LR).
    """
    other = [0, 1, 2]
    other.remove(lr_axis)
    a, b = other

    def _basis(grad, *args):
        grad = grad / np.linalg.norm(grad, axis=1, keepdims=True)

        sagittal = grad[:, [a, b]]
        second2 = sagittal[:, ::-1] * np.array([1, -1], dtype=np.float32)

        dets = np.linalg.det(np.stack([sagittal, second2], -1))
        second2 = second2 * dets[:, None]
        second2 = second2 / (np.linalg.norm(second2, axis=1, keepdims=True) + 1e-8)

        second = np.zeros_like(grad, dtype=np.float32)
        second[:, a] = second2[:, 0]
        second[:, b] = second2[:, 1]

        third = np.cross(second, grad)
        third = third / (np.linalg.norm(third, axis=1, keepdims=True) + 1e-8)

        return np.stack([grad, second, third], -1)

    return _basis


def make_get_local_basis_stable(direction_mat: np.ndarray):
    """
    Stable anatomy-guided basis for laterally curved spines.

    The tangent still follows the local curve direction, but the AP/LR axes are
    derived from fixed world anatomical references instead of the tangent's
    sagittal projection alone. This reduces frame wobble for scoliosis-like
    left-right curvature.
    """
    world_from_spatial = direction_mat.astype(np.float32, copy=False)
    # direction_mat is a voxel-axis direction matrix with unit-length columns.
    # Use transpose instead of np.linalg.inv to avoid fragile LAPACK calls in some local envs.
    spatial_from_world = world_from_spatial.T.astype(np.float32, copy=False)
    posterior_ref = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    right_ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    superior_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    def _basis(grad, *args):
        grad = normalize_rows(grad)
        world_grad = normalize_rows(apply_linear_3x3(world_from_spatial, grad))

        second_world = np.zeros_like(world_grad, dtype=np.float32)
        prev_second = None
        for i, tangent_world in enumerate(world_grad):
            ap_axis = project_onto_plane(posterior_ref, tangent_world)
            if np.linalg.norm(ap_axis) < 1e-6 and prev_second is not None:
                ap_axis = project_onto_plane(prev_second, tangent_world)
            if np.linalg.norm(ap_axis) < 1e-6:
                ap_axis = project_onto_plane(right_ref, tangent_world)
            if np.linalg.norm(ap_axis) < 1e-6:
                ap_axis = project_onto_plane(superior_ref, tangent_world)
            if np.linalg.norm(ap_axis) < 1e-6:
                ap_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)

            if prev_second is not None and float(np.dot(ap_axis, prev_second)) < 0.0:
                ap_axis = -ap_axis

            second_world[i] = normalize_vector(ap_axis)
            prev_second = second_world[i]

        second = apply_linear_3x3(spatial_from_world, second_world)
        second = second - grad * np.sum(second * grad, axis=1, keepdims=True)
        second = normalize_rows(second)
        third = normalize_rows(np.cross(second, grad))
        return np.stack([grad, second, third], -1)

    return _basis


def postprocess_basis_inplace(inter: Interpolator, direction_mat: np.ndarray,
                             force_axis2_right: bool = True,
                             force_axis1_posterior: bool = True,
                             enforce_continuity: bool = True):
    """
    Stabilize basis signs so:
    - local axis2 (LR) points to +R in world
    - local axis1 (AP) points to +P (posterior) in world
    - frames do not flip along the curve
    """
    B = inter.basis
    if B is None or len(B) == 0:
        return

    A = direction_mat.astype(np.float32, copy=False)
    mid = len(B) // 2

    v_right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_posterior = np.array([0.0, -1.0, 0.0], dtype=np.float32)  # -Y is posterior in RAS

    Bw = A @ B[mid]
    col1 = Bw[:, 1]
    col2 = Bw[:, 2]

    s1 = 1.0
    s2 = 1.0
    if force_axis1_posterior:
        s1 = 1.0 if float(np.dot(col1, v_posterior)) >= 0 else -1.0
    if force_axis2_right:
        s2 = 1.0 if float(np.dot(col2, v_right)) >= 0 else -1.0

    B[:, :, 1] *= s1
    B[:, :, 2] *= s2

    # keep right-handedness
    Bw2 = A @ B[mid]
    if float(np.linalg.det(Bw2)) < 0:
        B[:, :, 0] *= -1.0

    if enforce_continuity:
        for i in range(1, len(B)):
            if float(np.dot(B[i, :, 0], B[i - 1, :, 0])) < 0:
                B[i, :, :] *= -1.0

    inter.basis = B


# -----------------------------
# Depedicle and mask
# -----------------------------

def remove_spine_labels_after_split(label_image: np.ndarray, verbose: bool = False) -> np.ndarray:
    """
    Depedicle heuristic.
    Expects label_image shape (T, AP, LR).
    """
    depth, ap, lr = label_image.shape
    center_ap = ap // 2

    unique_labels = np.unique(label_image)
    unique_labels = unique_labels[unique_labels != 0]

    count_modified = 0
    for lab in unique_labels:
        vol_before = np.sum(label_image == lab)

        for h in range(center_ap, ap):
            if lab not in label_image[:, h, lr // 2]:
                mask_slice = (label_image[:, h:ap, :] == lab)
                if np.sum(mask_slice) > 0:
                    label_image[:, h:ap, :][mask_slice] = 0
                break

        vol_after = np.sum(label_image == lab)
        if vol_before != vol_after:
            count_modified += 1

    if count_modified > 0 and verbose:
        logger.info(f"  [Depedicle] Processed {count_modified} vertebrae.")
    return label_image


def remove_small_connected_components(slice_img: np.ndarray, area_threshold: int) -> np.ndarray:
    contours, _ = cv2.findContours(slice_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = [c for c in contours if cv2.contourArea(c) > area_threshold]
    out = np.zeros_like(slice_img)
    cv2.drawContours(out, filtered, -1, (255), thickness=cv2.FILLED)
    return out


def extract_mask_volume(label_data: np.ndarray, label: int, area_threshold: int = 20) -> np.ndarray:
    loc = np.where(label_data == label)
    if loc[0].size == 0:
        return np.zeros(label_data.shape, dtype=np.uint8)

    z0, z1 = int(min(loc[2])), int(max(loc[2]))
    other = ((label_data != label) & (label_data != 0)).astype(np.uint8)
    label_bin = (label_data == label).astype(np.uint8)

    mask_vol = np.zeros(label_data.shape, dtype=np.uint8)
    for zi in range(z0, z1 + 1):
        slice_img = np.uint8(label_bin[:, :, zi] * 255)
        cleaned = remove_small_connected_components(slice_img, area_threshold)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        all_contours = np.vstack(contours)
        rect = cv2.minAreaRect(all_contours)
        box = cv2.boxPoints(rect)
        pts = np.int32(box)

        center = rect[0]
        scaled = ((pts - center) * 1.1) + center
        scaled = np.int32(scaled)

        bbox = np.zeros_like(label_data[:, :, 0], np.uint8)
        cv2.fillPoly(bbox, [scaled], 255)
        bbox[other[:, :, zi] == 1] = 0
        mask_vol[:, :, zi] = bbox

    return mask_vol



# -----------------------------
# Cropping and saving
# -----------------------------

def clean_crop_boundary_labels(
        vol_lbl: np.ndarray,
        target_lab: int,
        all_labels: list,
        ratio_threshold: float = 0.5,
) -> Tuple[np.ndarray, list]:
    """
    Zero out tiny end-of-spine labels that appear as useless fragments in a crop.

    Each crop is centered on `target_lab` and naturally contains several neighbouring
    labels — that is expected and useful for the model.  However, the top-most or
    bottom-most label of the entire spine can show up as a tiny sliver at the edge
    of the crop because it was only partially captured in the original scan.  These
    fragments are too small to provide context and should be removed.

    Only the globally lowest and highest label IDs are candidates for removal.
    They are removed when their voxel count in this crop is small relative to the
    median label size in the same crop.

    Args:
        vol_lbl:          Cropped label array (T, AP, LR), modified in-place.
        target_lab:       The vertebra ID this crop is centred on.
        all_labels:       Sorted list of ALL label IDs for this patient (used to
                          identify the top/bottom spine labels).
        ratio_threshold:  An end label is removed if its voxels in this crop are
                          < ratio_threshold * median_label_voxels_in_crop.
                          Default 0.5 (50 % of median).

    Returns:
        (vol_lbl, removed): The cleaned array and a list of (label_id, voxel_count)
                            that were zeroed out.
    """
    if len(all_labels) < 3:
        return vol_lbl, []

    end_labels = {all_labels[0], all_labels[-1]}

    # Count every non-zero label present in this crop
    labels_in_crop = [int(l) for l in np.unique(vol_lbl) if l != 0]
    if len(labels_in_crop) < 2:
        return vol_lbl, []

    counts = {l: int(np.sum(vol_lbl == l)) for l in labels_in_crop}

    # Median count of all labels in the crop (robust reference)
    all_counts = list(counts.values())
    median_count = float(np.median(all_counts))
    if median_count <= 0:
        return vol_lbl, []

    threshold = ratio_threshold * median_count
    removed = []

    for lab in labels_in_crop:
        if lab not in end_labels:
            continue
        if counts[lab] < threshold:
            vol_lbl[vol_lbl == lab] = 0
            removed.append((lab, counts[lab]))

    return vol_lbl, removed


def clean_disconnected_label_fragments(
        vol_lbl: np.ndarray,
        target_lab: int,
        size_ratio_threshold: float = 0.1,
) -> Tuple[np.ndarray, list]:
    """
    Remove disconnected fragments from ANY label in the crop (professional best practice).

    After straightening and depedicling, small vertebra fragments can become disconnected
    and persist in neighboring crops. This function uses 3D connected component analysis
    to identify and remove small disconnected fragments that are likely artifacts.

    For each label present in the crop, the largest connected component is kept.
    All smaller components are zeroed out if they are below size_ratio_threshold
    relative to the largest component of that label.

    Args:
        vol_lbl:              Cropped label array (T, AP, LR), modified in-place.
        target_lab:           The vertebra ID this crop is centred on (for logging).
        size_ratio_threshold: Remove components smaller than this fraction of the largest.
                              Default 0.1 (10% of largest component). Lower = more aggressive.

    Returns:
        (vol_lbl, removed): The cleaned array and a list of (label_id, num_components_removed, voxels_removed)
                            for labels that had fragments removed.
    """
    from scipy import ndimage

    removed = []
    labels_in_crop = [int(l) for l in np.unique(vol_lbl) if l != 0]
    structure = ndimage.generate_binary_structure(rank=3, connectivity=2)  # 26-connectivity

    for lab in labels_in_crop:
        # Binary mask for this label
        mask = (vol_lbl == lab)
        if not np.any(mask):
            continue

        # Find connected components in 3D (explicit 26-connectivity to avoid over-splitting diagonals).
        labeled_array, num_components = ndimage.label(mask, structure=structure)

        if num_components <= 1:
            # No fragmentation detected
            continue

        # Find size of each component
        component_sizes = np.bincount(labeled_array.ravel())
        if len(component_sizes) <= 1:
            continue

        # Largest component (index 0 is background)
        foreground_sizes = component_sizes[1:]
        largest_size = int(np.max(foreground_sizes))
        size_threshold = float(size_ratio_threshold) * float(largest_size)

        # Count and remove small components
        removed_count = 0
        removed_voxels = 0

        for comp_id in range(1, num_components + 1):
            comp_size = int(component_sizes[comp_id])
            if comp_size < size_threshold and comp_size < largest_size:
                # Remove this small component
                vol_lbl[labeled_array == comp_id] = 0
                removed_count += 1
                removed_voxels += comp_size

        if removed_count > 0:
            removed.append((lab, removed_count, removed_voxels))

    return vol_lbl, removed


def clean_disconnected_fragments_global(
        straight_lbl: np.ndarray,
        size_ratio_threshold: float = 0.1,
) -> Tuple[np.ndarray, list]:
    """
    Global fragment cleanup before crop extraction.

    Why this exists:
    Per-crop cleaning can miss a spillover fragment when that fragment is the only visible
    piece of a label inside a crop. Global cleaning sees the full straightened label volume,
    so disconnected tiny components can be removed reliably before any crop is made.

    Rules (conservative):
    - For each non-zero label, find 3D connected components with 26-connectivity.
    - Keep the largest component.
    - Remove only components that are both:
      1) smaller than the largest component, and
      2) below `size_ratio_threshold * largest_component_size`.
    """
    from scipy import ndimage

    removed = []
    labels = [int(l) for l in np.unique(straight_lbl) if l != 0]
    structure = ndimage.generate_binary_structure(rank=3, connectivity=2)  # 26-connectivity

    for lab in labels:
        mask = (straight_lbl == lab)
        if not np.any(mask):
            continue

        labeled_array, num_components = ndimage.label(mask, structure=structure)
        if num_components <= 1:
            continue

        component_sizes = np.bincount(labeled_array.ravel())
        if len(component_sizes) <= 1:
            continue

        foreground_sizes = component_sizes[1:]
        largest_size = int(np.max(foreground_sizes))
        size_threshold = float(size_ratio_threshold) * float(largest_size)

        removed_count = 0
        removed_voxels = 0

        for comp_id in range(1, num_components + 1):
            comp_size = int(component_sizes[comp_id])
            if comp_size < size_threshold and comp_size < largest_size:
                straight_lbl[labeled_array == comp_id] = 0
                removed_count += 1
                removed_voxels += comp_size

        if removed_count > 0:
            removed.append((lab, removed_count, removed_voxels))

    return straight_lbl, removed


def clean_tiny_label_spillover(
        vol_lbl: np.ndarray,
        target_lab: int,
        global_label_counts: dict,
        min_voxels: int = 64,
        global_ratio_threshold: float = 0.01,
        edge_margin_t: int = 1,
) -> Tuple[np.ndarray, list]:
    """
    Remove tiny cross-crop spillover labels that survive CC-based cleaning.

    Why this exists:
    A tiny sliver can remain connected to a distant vertebra through a thin bridge, so
    connected-component cleanup keeps it. In a specific crop, that sliver is usually:
      - very small compared to the label's global size, and
      - touching the crop T boundary (top/bottom of the crop window).

    Conservative rule:
    For labels other than `target_lab`, remove a label from the crop if:
      local_count < max(min_voxels, global_ratio_threshold * global_label_count)
      AND the label touches the crop T boundary. The boundary tolerance is
      `max(edge_margin_t, 6% of crop T size)`.
    """
    removed = []
    dt = int(vol_lbl.shape[0])
    effective_edge_margin_t = int(max(edge_margin_t, int(round(0.06 * dt))))
    labels_in_crop = [int(l) for l in np.unique(vol_lbl) if l != 0]

    for lab in labels_in_crop:
        if lab == int(target_lab):
            continue

        local_count = int(np.sum(vol_lbl == lab))
        if local_count <= 0:
            continue

        global_count = int(global_label_counts.get(lab, 0))
        if global_count <= 0:
            # If global size is unknown, skip to avoid false positives.
            continue

        threshold = max(float(min_voxels), float(global_ratio_threshold) * float(global_count))
        if float(local_count) >= threshold:
            continue

        coords = np.argwhere(vol_lbl == lab)
        if coords.size == 0:
            continue

        t = coords[:, 0]
        touches_t_edge = bool(
            np.any(t <= effective_edge_margin_t) or
            np.any(t >= (dt - 1 - effective_edge_margin_t))
        )
        if not touches_t_edge:
            continue

        vol_lbl[vol_lbl == lab] = 0
        removed.append((lab, local_count, int(round(threshold)), global_count))

    return vol_lbl, removed


def extract_3d_volume_from_start(data: np.ndarray,
                                 start_t_ap_lr,
                                 size_t_ap_lr=(256, 128, 128),
                                 return_meta: bool = False,
                                 meta_extra: Optional[Dict[str, Any]] = None):
    """
    data shape: (T, AP, LR)
    start: (t0, ap0, lr0)
    size: (dt, dap, dlr)
    Returns exactly (dt, dap, dlr), padding only when the requested window cannot
    fit inside the source volume.
    """
    t0, a0, l0 = [int(x) for x in start_t_ap_lr]
    dt, dap, dlr = [int(x) for x in size_t_ap_lr]

    t1 = t0 + dt
    a1 = a0 + dap
    l1 = l0 + dlr

    it0 = max(0, t0)
    ia0 = max(0, a0)
    il0 = max(0, l0)
    it1 = min(data.shape[0], t1)
    ia1 = min(data.shape[1], a1)
    il1 = min(data.shape[2], l1)

    cut = data[it0:it1, ia0:ia1, il0:il1]
    out = np.zeros((dt, dap, dlr), dtype=data.dtype)

    st0 = max(0, -t0)
    st1 = max(0, -a0)
    st2 = max(0, -l0)

    out[st0:st0 + cut.shape[0],
        st1:st1 + cut.shape[1],
        st2:st2 + cut.shape[2]] = cut

    if not return_meta:
        return out

    total_voxels = int(dt * dap * dlr)
    copied_voxels = int(cut.size)
    meta: Dict[str, Any] = {
        "requested_start_t_ap_lr": [int(t0), int(a0), int(l0)],
        "requested_stop_t_ap_lr": [int(t1), int(a1), int(l1)],
        "source_start_t_ap_lr": [int(it0), int(ia0), int(il0)],
        "source_stop_t_ap_lr": [int(it1), int(ia1), int(il1)],
        "copied_fraction": float(copied_voxels / max(total_voxels, 1)),
        "touches_source_boundary": bool(
            t0 < 0 or a0 < 0 or l0 < 0 or
            t1 > data.shape[0] or a1 > data.shape[1] or l1 > data.shape[2]
        ),
    }
    if meta_extra:
        meta.update(meta_extra)
    return out, meta


def extract_3d_volume(data: np.ndarray,
                      center_t_ap_lr,
                      size_t_ap_lr=(256, 128, 128),
                      return_meta: bool = False):
    """
    data shape: (T, AP, LR)
    center: (t, ap, lr) float ok
    size: (dt, dap, dlr)
    Returns: exactly (dt, dap, dlr), with the extracted content centered in the output.
    """
    t, ap, lr = center_t_ap_lr
    dt, dap, dlr = [int(x) for x in size_t_ap_lr]

    start_t_ap_lr = (
        int(np.round(t)) - dt // 2,
        int(np.round(ap)) - dap // 2,
        int(np.round(lr)) - dlr // 2,
    )
    return extract_3d_volume_from_start(
        data=data,
        start_t_ap_lr=start_t_ap_lr,
        size_t_ap_lr=size_t_ap_lr,
        return_meta=return_meta,
        meta_extra={"strategy": "centered"},
    )


def plan_crop_aoi_bounds(vol_lbl: np.ndarray,
                         target_lab: int,
                         aoi_padding: int) -> Dict[str, Any]:
    dt, dap, dlr = [int(x) for x in vol_lbl.shape]
    padding = int(max(0, aoi_padding))
    full_bounds = {"ap": [0, dap], "lr": [0, dlr]}

    meta: Dict[str, Any] = {
        "enabled": bool(padding > 0),
        "padding": padding,
        "source_shape_t_ap_lr": [dt, dap, dlr],
        "raw_label_envelope_ap_lr": None,
        "target_label_envelope_ap_lr": None,
        "aoi_bounds_ap_lr": full_bounds,
        "aoi_size_ap_lr": [dap, dlr],
        "retained_volume_fraction": 1.0,
        "applied": False,
        "reason": "disabled" if padding <= 0 else "full_crop",
    }
    if padding <= 0:
        return meta

    coords = np.argwhere(vol_lbl != 0)
    if coords.size == 0:
        meta["reason"] = "no_labels_in_crop"
        return meta

    ap_min = int(coords[:, 1].min())
    ap_max = int(coords[:, 1].max())
    lr_min = int(coords[:, 2].min())
    lr_max = int(coords[:, 2].max())
    meta["raw_label_envelope_ap_lr"] = {
        "min": [ap_min, lr_min],
        "max": [ap_max, lr_max],
    }

    target_coords = np.argwhere(vol_lbl == int(target_lab))
    if target_coords.size > 0:
        tap_min = int(target_coords[:, 1].min())
        tap_max = int(target_coords[:, 1].max())
        tlr_min = int(target_coords[:, 2].min())
        tlr_max = int(target_coords[:, 2].max())
        meta["target_label_envelope_ap_lr"] = {
            "min": [tap_min, tlr_min],
            "max": [tap_max, tlr_max],
        }
        ap_min = min(ap_min, tap_min)
        ap_max = max(ap_max, tap_max)
        lr_min = min(lr_min, tlr_min)
        lr_max = max(lr_max, tlr_max)

    ap0 = max(0, ap_min - padding)
    ap1 = min(dap, ap_max + padding + 1)
    lr0 = max(0, lr_min - padding)
    lr1 = min(dlr, lr_max + padding + 1)

    if target_coords.size > 0:
        ap0 = min(ap0, int(target_coords[:, 1].min()))
        ap1 = max(ap1, int(target_coords[:, 1].max()) + 1)
        lr0 = min(lr0, int(target_coords[:, 2].min()))
        lr1 = max(lr1, int(target_coords[:, 2].max()) + 1)
        ap0 = max(0, ap0)
        ap1 = min(dap, ap1)
        lr0 = max(0, lr0)
        lr1 = min(dlr, lr1)

    meta["aoi_bounds_ap_lr"] = {"ap": [int(ap0), int(ap1)], "lr": [int(lr0), int(lr1)]}
    meta["aoi_size_ap_lr"] = [int(max(0, ap1 - ap0)), int(max(0, lr1 - lr0))]
    kept_voxels = int(dt * max(0, ap1 - ap0) * max(0, lr1 - lr0))
    total_voxels = int(max(1, dt * dap * dlr))
    meta["retained_volume_fraction"] = float(kept_voxels / total_voxels)
    meta["applied"] = bool(ap0 > 0 or ap1 < dap or lr0 > 0 or lr1 < dlr)
    meta["reason"] = "tightened" if meta["applied"] else "full_crop"
    return meta


def apply_crop_aoi(vol_ct: np.ndarray,
                   vol_lbl: np.ndarray,
                   target_lab: int,
                   aoi_padding: int,
                   recenter: bool = False) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    meta = plan_crop_aoi_bounds(vol_lbl=vol_lbl, target_lab=target_lab, aoi_padding=aoi_padding)
    meta["recenter_requested"] = bool(recenter)
    meta["recenter_applied"] = False
    meta["placement_bounds_ap_lr"] = dict(meta.get("aoi_bounds_ap_lr", {"ap": [0, vol_lbl.shape[1]], "lr": [0, vol_lbl.shape[2]]}))
    if not meta.get("enabled", False) or not meta.get("applied", False):
        return vol_ct, vol_lbl, meta

    bounds = meta["aoi_bounds_ap_lr"]
    ap0, ap1 = [int(x) for x in bounds["ap"]]
    lr0, lr1 = [int(x) for x in bounds["lr"]]
    cut_ct = vol_ct[:, ap0:ap1, lr0:lr1]
    cut_lbl = vol_lbl[:, ap0:ap1, lr0:lr1]

    out_ct = np.zeros_like(vol_ct)
    out_lbl = np.zeros_like(vol_lbl)
    if recenter:
        dap = int(vol_lbl.shape[1])
        dlr = int(vol_lbl.shape[2])
        cut_ap = int(cut_lbl.shape[1])
        cut_lr = int(cut_lbl.shape[2])
        dst_ap0 = max(0, (dap - cut_ap) // 2)
        dst_lr0 = max(0, (dlr - cut_lr) // 2)
        dst_ap1 = dst_ap0 + cut_ap
        dst_lr1 = dst_lr0 + cut_lr
        out_ct[:, dst_ap0:dst_ap1, dst_lr0:dst_lr1] = cut_ct
        out_lbl[:, dst_ap0:dst_ap1, dst_lr0:dst_lr1] = cut_lbl
        meta["recenter_applied"] = True
        meta["placement_bounds_ap_lr"] = {"ap": [int(dst_ap0), int(dst_ap1)], "lr": [int(dst_lr0), int(dst_lr1)]}
        meta["reason"] = "tightened_recentered"
    else:
        out_ct[:, ap0:ap1, lr0:lr1] = cut_ct
        out_lbl[:, ap0:ap1, lr0:lr1] = cut_lbl
        meta["placement_bounds_ap_lr"] = {"ap": [int(ap0), int(ap1)], "lr": [int(lr0), int(lr1)]}
    return out_ct, out_lbl, meta


def compute_label_border_touch_stats(label_data: np.ndarray,
                                     lab: int,
                                     edge_margin: int = 1) -> Dict[str, Any]:
    mask = (label_data == int(lab))
    if not np.any(mask):
        return {
            "present": False,
            "voxel_count": 0,
            "ap_lr_touch_fraction": 0.0,
            "touches_ap_lr_edge": False,
            "touches_t_edge": False,
            "bbox_min_t_ap_lr": None,
            "bbox_max_t_ap_lr": None,
        }

    coords = np.argwhere(mask)
    dt, dap, dlr = label_data.shape
    margin = max(0, int(edge_margin))

    t = coords[:, 0]
    ap = coords[:, 1]
    lr = coords[:, 2]

    ap_lr_touch = (ap <= margin) | (ap >= (dap - 1 - margin)) | (lr <= margin) | (lr >= (dlr - 1 - margin))
    touches_t = bool(np.any(t <= margin) or np.any(t >= (dt - 1 - margin)))

    return {
        "present": True,
        "voxel_count": int(coords.shape[0]),
        "ap_lr_touch_fraction": float(np.mean(ap_lr_touch)),
        "touches_ap_lr_edge": bool(np.any(ap_lr_touch)),
        "touches_t_edge": touches_t,
        "bbox_min_t_ap_lr": [int(x) for x in coords.min(axis=0).tolist()],
        "bbox_max_t_ap_lr": [int(x) for x in coords.max(axis=0).tolist()],
    }


def analyze_full_volume_label_quality(input_lbl: np.ndarray,
                                      straight_lbl_raw: np.ndarray,
                                      lab: int,
                                      input_zooms_xyz: np.ndarray,
                                      step_mm: float,
                                      max_edge_touch_fraction: float,
                                      min_volume_ratio: float,
                                      max_volume_ratio: float,
                                      edge_margin: int = 1) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []
    input_count = int(np.sum(input_lbl == int(lab)))
    output_count = int(np.sum(straight_lbl_raw == int(lab)))
    input_voxel_volume = float(np.prod(np.asarray(input_zooms_xyz, dtype=np.float32)))
    output_voxel_volume = float(step_mm)
    input_volume_mm3 = float(input_count) * input_voxel_volume
    output_volume_mm3 = float(output_count) * output_voxel_volume
    volume_ratio = None
    if input_volume_mm3 > 0.0:
        volume_ratio = float(output_volume_mm3 / input_volume_mm3)

    touch_stats = compute_label_border_touch_stats(straight_lbl_raw, lab, edge_margin=edge_margin)

    if input_count > 0 and output_count == 0:
        record_issue(
            issues,
            code="missing_after_straightening",
            severity="fatal",
            metric="output_voxel_count",
            value=0,
            threshold=1,
        )

    if touch_stats["present"] and float(touch_stats["ap_lr_touch_fraction"]) > float(max_edge_touch_fraction):
        record_issue(
            issues,
            code="full_ap_lr_edge_touch",
            severity="fatal",
            metric="ap_lr_touch_fraction",
            value=float(touch_stats["ap_lr_touch_fraction"]),
            threshold=float(max_edge_touch_fraction),
        )

    if volume_ratio is not None and (volume_ratio < float(min_volume_ratio) or volume_ratio > float(max_volume_ratio)):
        record_issue(
            issues,
            code="full_volume_ratio_out_of_range",
            severity="warning",
            metric="volume_ratio",
            value=float(volume_ratio),
            threshold=[float(min_volume_ratio), float(max_volume_ratio)],
        )

    return {
        "label": int(lab),
        "input_voxel_count": input_count,
        "output_voxel_count": output_count,
        "input_volume_mm3": input_volume_mm3,
        "output_volume_mm3": output_volume_mm3,
        "volume_ratio": volume_ratio,
        "touch_stats": touch_stats,
        "issues": issues,
        "fatal": any(str(x.get("severity")) == "fatal" for x in issues),
    }


def analyze_crop_quality(vol_lbl: np.ndarray,
                         target_lab: int,
                         global_label_counts: Dict[int, int],
                         crop_meta: Dict[str, Any],
                         min_target_coverage: float,
                         max_edge_touch_fraction: float,
                         edge_margin: int = 1) -> Dict[str, Any]:
    issues: List[Dict[str, Any]] = []
    local_count = int(np.sum(vol_lbl == int(target_lab)))
    global_count = int(global_label_counts.get(int(target_lab), 0))
    target_coverage = None
    if global_count > 0:
        target_coverage = float(local_count / float(global_count))

    touch_stats = compute_label_border_touch_stats(vol_lbl, target_lab, edge_margin=edge_margin)

    if local_count == 0:
        record_issue(
            issues,
            code="missing_in_crop",
            severity="fatal",
            metric="target_voxel_count",
            value=0,
            threshold=1,
        )

    if target_coverage is not None and target_coverage < float(min_target_coverage):
        record_issue(
            issues,
            code="crop_target_coverage_low",
            severity="fatal",
            metric="target_coverage",
            value=float(target_coverage),
            threshold=float(min_target_coverage),
        )

    if touch_stats["present"] and float(touch_stats["ap_lr_touch_fraction"]) > float(max_edge_touch_fraction):
        record_issue(
            issues,
            code="crop_ap_lr_edge_touch",
            severity="fatal",
            metric="ap_lr_touch_fraction",
            value=float(touch_stats["ap_lr_touch_fraction"]),
            threshold=float(max_edge_touch_fraction),
        )

    if bool(crop_meta.get("touches_source_boundary", False)):
        record_issue(
            issues,
            code="crop_hit_source_boundary",
            severity="warning",
            detail="crop window had to be padded because it exceeded the straightened volume",
            metric="copied_fraction",
            value=float(crop_meta.get("copied_fraction", 0.0)),
        )

    return {
        "label": int(target_lab),
        "local_voxel_count": local_count,
        "global_voxel_count": global_count,
        "target_coverage": target_coverage,
        "touch_stats": touch_stats,
        "crop_meta": crop_meta,
        "issues": issues,
        "fatal": any(str(x.get("severity")) == "fatal" for x in issues),
    }


def save_local_identity(data: np.ndarray, out_path: str, dtype=None):
    if dtype is not None:
        data = data.astype(dtype, copy=False)
    aff = np.eye(4, dtype=np.float32)
    img = nib.Nifti1Image(data, aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    nib.save(img, out_path)


def save_true_ras_from_local(data_t_ap_lr: np.ndarray, out_path: str, dtype=None, flip_ap: bool = True):
    """
    Convert local (T, AP, LR) to a true RAS oriented NIfTI by permuting/flipping data.

    Output array is (R, A, S) = (LR, AP, T). This changes the saved data shape.
    """
    x = data_t_ap_lr
    if flip_ap:
        x = x[:, ::-1, :]
    x = np.transpose(x, (2, 1, 0))  # (LR, AP, T)

    if dtype is not None:
        x = x.astype(dtype, copy=False)

    aff = np.eye(4, dtype=np.float32)
    img = nib.Nifti1Image(x, aff)
    img.set_qform(aff, code=1)
    img.set_sform(aff, code=1)
    nib.save(img, out_path)



# -----------------------------------------------------------------------
# Lateral (in-plane) drift correction — second-pass straightening step
# -----------------------------------------------------------------------

def correct_lateral_drift(
    straight_ct: np.ndarray,
    straight_lbl: np.ndarray,
    step_mm: float = 1.0,
    smooth_mm: float = 20.0,
    correct_lr: bool = True,
    correct_ap: bool = False,
    min_slices: int = 5,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Detect and correct residual lateral/AP drift in an already-straightened volume.

    After the main straightening the spine axis is aligned with T, but a scoliotic
    spine can still drift left-right (and/or anterior-posterior) across slices because
    each cross-section was sampled perpendicular to the curve without enforcing that
    all vertebra centroids land at the same in-plane position.

    This function:
    1. Computes the AP and LR centroid of all vertebra voxels at each T slice.
    2. Interpolates over empty slices and fits a smooth spline (smoothing = *smooth_mm*).
    3. Applies a T-dependent sub-voxel in-plane shift so every slice's centroid lands
       at the global median centroid.

    The correction is applied with ``scipy.ndimage.shift`` (bilinear for CT, nearest-
    neighbour for labels) so no new resampling artefacts are introduced in T.

    Parameters
    ----------
    straight_ct, straight_lbl : (T, AP, LR) arrays.
    step_mm                   : T-slice spacing in mm (used for smoothing length).
    smooth_mm                 : Gaussian smoothing applied to the raw centroid curve.
    correct_lr                : Correct left-right drift (default True).
    correct_ap                : Correct anterior-posterior drift (default False).
    min_slices                : Minimum number of occupied slices required; if fewer
                                are present the volume is returned unchanged.

    Returns
    -------
    corrected_ct, corrected_lbl : volumes with the same shape as input.
    meta                        : dict with correction statistics.
    """
    from scipy.ndimage import shift as _nd_shift

    T, AP, LR = straight_lbl.shape
    ap_center = AP / 2.0
    lr_center = LR / 2.0

    # --- 1. Compute per-slice LR and AP centroid of vertebra voxels ----------
    ap_drift = np.full(T, np.nan, dtype=np.float64)
    lr_drift = np.full(T, np.nan, dtype=np.float64)

    for t in range(T):
        sl = straight_lbl[t]  # (AP, LR)
        mask = sl != 0
        if not np.any(mask):
            continue
        coords = np.argwhere(mask)  # (N, 2) in (AP, LR)
        ap_drift[t] = float(np.mean(coords[:, 0]))
        lr_drift[t] = float(np.mean(coords[:, 1]))

    valid = np.where(~np.isnan(lr_drift))[0]
    if len(valid) < int(min_slices):
        meta = {"applied": False, "reason": f"too_few_occupied_slices ({len(valid)} < {min_slices})"}
        return straight_ct, straight_lbl, meta

    # --- 2. Interpolate over gaps and apply Gaussian smoothing ----------------
    t_all = np.arange(T, dtype=np.float64)

    def _smooth_drift(raw: np.ndarray) -> np.ndarray:
        # Fill NaNs by linear interpolation across valid points.
        filled = raw.copy()
        nan_mask = np.isnan(filled)
        if np.any(nan_mask):
            filled[nan_mask] = np.interp(t_all[nan_mask], valid.astype(float), raw[valid])
        # Gaussian smooth.
        sigma = max(float(smooth_mm) / max(float(step_mm), 1e-6), 0.5)
        from scipy.ndimage import gaussian_filter1d
        return gaussian_filter1d(filled, sigma=float(sigma))

    lr_smooth  = _smooth_drift(lr_drift)
    ap_smooth  = _smooth_drift(ap_drift)

    # Global target: overall median (robust to outliers).
    lr_target = float(np.nanmedian(lr_drift[valid]))
    ap_target = float(np.nanmedian(ap_drift[valid]))

    # Shift needed to move centroid to target (positive = shift array toward higher index).
    lr_shift_per_t = lr_target - lr_smooth   # shape (T,)
    ap_shift_per_t = ap_target - ap_smooth

    max_lr_shift = float(np.max(np.abs(lr_shift_per_t)))
    max_ap_shift = float(np.max(np.abs(ap_shift_per_t)))

    # --- 3. Apply per-slice shift ---------------------------------------------
    do_lr = correct_lr and max_lr_shift > 0.5   # skip if drift is sub-voxel
    do_ap = correct_ap and max_ap_shift > 0.5

    if not do_lr and not do_ap:
        meta = {
            "applied": False,
            "reason": "max_drift_below_threshold",
            "max_lr_drift_vox": round(max_lr_shift, 3),
            "max_ap_drift_vox": round(max_ap_shift, 3),
        }
        return straight_ct, straight_lbl, meta

    out_ct  = np.zeros_like(straight_ct)
    out_lbl = np.zeros_like(straight_lbl)

    for t in range(T):
        ap_s = float(ap_shift_per_t[t]) if do_ap else 0.0
        lr_s = float(lr_shift_per_t[t]) if do_lr else 0.0
        out_ct[t]  = _nd_shift(straight_ct[t],  shift=(ap_s, lr_s), order=1, mode="constant", cval=0.0)
        out_lbl[t] = _nd_shift(straight_lbl[t], shift=(ap_s, lr_s), order=0, mode="constant", cval=0).astype(np.uint16)

    meta = {
        "applied": True,
        "correct_lr": bool(do_lr),
        "correct_ap": bool(do_ap),
        "max_lr_drift_vox": round(max_lr_shift, 3),
        "max_ap_drift_vox": round(max_ap_shift, 3),
        "lr_target_vox": round(lr_target, 3),
        "ap_target_vox": round(ap_target, 3),
        "smooth_mm": float(smooth_mm),
    }
    return out_ct, out_lbl, meta


# -----------------------------
# Main per case
# -----------------------------

def process_mask3d(ct_path: str,
                   label_path: str,
                   json_path: str,
                   vertebrae_ids,
                   output_folder: str,
                   straight_shape_ap_lr=(128, 128),
                   step_mm: float = 1.0,
                   crop_size_t_ap_lr=(256, 128, 128),
                   basis_mode: str = "auto",
                   save_mode: str = "local",
                   win_min: float = -300.0,
                   win_max: float = 800.0,
                   curve_extend: float = 20.0,
                   area_threshold: int = 20,
                   fix_curve_direction: bool = True,
                   qa: bool = False,
                   qa_fast: bool = False,
                   full_volume: bool = False,
                   full_volume_crop: bool = False,
                   full_volume_fix_t: bool = False,
                   body_only_center: bool = False,
                   out_ext: str = ".nii.gz",
                   verbose: bool = False,
                   clean_boundary_labels: bool = False,
                   boundary_label_ratio: float = 0.1,
                   clean_fragments: bool = False,
                   fragment_size_ratio: float = 0.1,
                   fragment_spill_min_voxels: int = 64,
                   fragment_spill_global_ratio: float = 0.01,
                   fragment_spill_edge_margin_t: int = 1,
                   safe_mode: bool = False,
                   curve_anchor_mode: str = "auto",
                   curve_smooth_mm: float = 0.0,
                   labels_distance_reject_outliers: bool = False,
                   interp_backend: str = "cpu",
                   gpu_device: int = 0,
                   slice_batch_size: int = 0,
                   save_windowed_hu_ct: bool = False,
                   problematic_action: Optional[str] = None,
                   smart_crop: bool = False,
                   aoi_padding: int = 0,
                   aoi_recenter: bool = False,
                   min_target_coverage: float = 0.9,
                   max_crop_edge_touch_fraction: float = 0.02,
                   max_full_edge_touch_fraction: float = 0.02,
                   min_full_volume_ratio: float = 0.35,
                   max_full_volume_ratio: float = 3.0,
                   lateral_straighten: bool = False,
                   lateral_straighten_smooth_mm: float = 20.0):
    basename = os.path.basename(ct_path).replace(".nii.gz", "").replace(".nii", "")
    effective_curve_anchor_mode = str(curve_anchor_mode).lower()
    if effective_curve_anchor_mode == "auto":
        effective_curve_anchor_mode = "seg_body" if safe_mode else "json"
    effective_curve_smooth_mm = float(curve_smooth_mm)
    if safe_mode and effective_curve_smooth_mm <= 0.0:
        effective_curve_smooth_mm = 10.0
    if effective_curve_anchor_mode == "labels_distance" and effective_curve_smooth_mm <= 0.0:
        effective_curve_smooth_mm = 6.0

    effective_basis_mode = str(basis_mode).lower()
    if safe_mode and effective_basis_mode == "auto":
        effective_basis_mode = "stable"
    if effective_curve_anchor_mode == "labels_distance" and effective_basis_mode == "auto":
        effective_basis_mode = "stable"
    effective_interp_backend = resolve_interp_backend(str(interp_backend), int(gpu_device))
    effective_slice_batch_size = resolve_interp_batch_size(
        int(slice_batch_size),
        effective_interp_backend,
        int(gpu_device),
    )

    effective_problematic_action = str(problematic_action or ("skip" if safe_mode else "warn")).lower()
    if effective_problematic_action not in {"warn", "skip"}:
        raise ValueError(f"Unsupported problematic_action: {problematic_action}")

    case_report: Dict[str, Any] = {
        "case_id": basename,
        "ct_path": str(ct_path),
        "label_path": str(label_path),
        "json_path": str(json_path) if json_path else None,
        "safe_mode": bool(safe_mode),
        "basis_mode_requested": str(basis_mode),
        "basis_mode_used": effective_basis_mode,
        "curve_anchor_mode_requested": str(curve_anchor_mode),
        "curve_anchor_mode_used": effective_curve_anchor_mode,
        "curve_smooth_mm": float(effective_curve_smooth_mm),
        "labels_distance_reject_outliers": bool(labels_distance_reject_outliers),
        "interp_backend_requested": str(interp_backend),
        "interp_backend_used": str(effective_interp_backend),
        "gpu_device": int(gpu_device),
        "slice_batch_size_requested": int(slice_batch_size),
        "slice_batch_size_used": int(effective_slice_batch_size),
        "save_windowed_hu_ct": bool(save_windowed_hu_ct),
        "problematic_action": effective_problematic_action,
        "smart_crop": bool(smart_crop),
        "aoi_padding": int(max(0, aoi_padding)),
        "aoi_recenter": bool(aoi_recenter),
        "curve_fit": {},
        "status": "error",
        "case_issues": [],
        "full_straightening_qc": [],
        "labels": [],
        "saved_labels": [],
        "skipped_labels": [],
        "counts": {"requested": 0, "saved": 0, "skipped": 0},
        "warnings": [],
    }

    if verbose:
        logger.info(f"Processing: {os.path.basename(ct_path)}")

    try:
        ct_nii = nib.load(ct_path)
        lbl_nii = nib.load(label_path)
        ct_aff = ct_nii.affine
        zooms = np.array(ct_nii.header.get_zooms()[:3], dtype=np.float32)
        # direction matrix maps spatial (voxel-mm) vectors -> world RAS vectors
        direction_mat = ct_aff[:3, :3].astype(np.float32) @ np.diag(1.0 / (zooms + 1e-8)).astype(np.float32)

        ct_data = ct_nii.get_fdata(dtype=np.float32)

        lbl_data = np.asanyarray(lbl_nii.dataobj).astype(np.uint16, copy=False)
        ct_data = window_ct(ct_data, win_min, win_max)

        j = None

        if json_path is not None and os.path.exists(json_path):
            try:
                with open(json_path, "r") as f:
                    j = json.load(f)
            except Exception as e:
                logger.warning(f"  Could not read case JSON {json_path}: {e}. Will use segmentation centroids instead.")
                j = None

        case_report["input_shape_xyz"] = [int(x) for x in lbl_data.shape]
        case_report["input_zooms_xyz"] = [float(x) for x in zooms.tolist()]
    except Exception as e:
        logger.error(f"  Failed to load data for {ct_path}: {e}")
        record_issue(case_report["case_issues"], code="load_failed", severity="fatal", detail=str(e))
        case_report["error"] = str(e)
        return case_report

    json_label_to_xyz = {}
    bad_entries = 0
    dup_labels = set()

    has_case_json = isinstance(j, list)
    centroid_source = "json" if has_case_json else "segmentation"

    if has_case_json:
        for e in j:
            if not isinstance(e, dict):
                continue
            if "label" not in e or "X" not in e or "Y" not in e or "Z" not in e:
                bad_entries += 1
                continue
            try:
                lab = int(e["label"])
                xyz = (float(e["X"]), float(e["Y"]), float(e["Z"]))
            except Exception:
                bad_entries += 1
                continue
            if lab in json_label_to_xyz:
                dup_labels.add(lab)
                continue
            json_label_to_xyz[lab] = xyz

    label_to_xyz: Dict[int, Tuple[float, float, float]] = {}
    curve_source_used = effective_curve_anchor_mode

    if effective_curve_anchor_mode == "json" and json_label_to_xyz:
        label_to_xyz = dict(json_label_to_xyz)
        curve_source_used = "json"
    else:
        if effective_curve_anchor_mode == "labels_distance":
            seg_anchor_mode = "distance"
        elif effective_curve_anchor_mode == "seg_body":
            seg_anchor_mode = "body"
        else:
            seg_anchor_mode = "centroid"
        for lab in np.unique(lbl_data):
            lab = int(lab)
            if lab == 0:
                continue
            anchor = compute_label_anchor(lbl_data == lab, zooms, mode=seg_anchor_mode)
            if anchor is None:
                continue
            label_to_xyz[lab] = tuple(float(x) for x in anchor.tolist())
        curve_source_used = "labels_distance" if effective_curve_anchor_mode == "labels_distance" else f"seg_{seg_anchor_mode}"

        if effective_curve_anchor_mode == "json" and not json_label_to_xyz:
            record_issue(
                case_report["case_issues"],
                code="curve_json_unavailable",
                severity="warning",
                detail="per-case JSON missing or unusable, fell back to segmentation anchors",
            )

    case_report["curve_anchor_mode_used"] = curve_source_used
    centroid_source = curve_source_used

    curve_labels = sorted([lab for lab in label_to_xyz.keys() if lab != 0])
    if len(curve_labels) < 2:
        logger.warning("  Skipping: Less than 2 vertebrae found, cannot build curve.")
        record_issue(case_report["case_issues"], code="too_few_curve_labels", severity="fatal", value=len(curve_labels), threshold=2)
        case_report["status"] = "skipped"
        return case_report

    present = {int(x) for x in np.unique(lbl_data) if int(x) != 0}
    source_labels = set(label_to_xyz.keys())

    if vertebrae_ids is not None and len(vertebrae_ids) > 0:
        expected = {int(v) for v in vertebrae_ids if int(v) != 0}
    else:
        expected = set(present)

    wanted = sorted(expected & present & source_labels)
    case_report["counts"]["requested"] = int(len(wanted))
    case_report["requested_labels"] = [int(x) for x in wanted]

    if vertebrae_ids is not None and len(vertebrae_ids) > 0:
        missing_in_seg = sorted(expected - present)
        if missing_in_seg:
            logger.warning(f"{basename}: expected labels missing in segmentation: {missing_in_seg}")
            record_issue(
                case_report["case_issues"],
                code="expected_labels_missing_in_seg",
                severity="warning",
                detail=str(missing_in_seg),
            )

        missing_in_source = sorted(expected - source_labels)
        if missing_in_source:
            logger.warning(
                f"{basename}: expected labels missing in centroids source ({centroid_source}): {missing_in_source}")
            record_issue(
                case_report["case_issues"],
                code="expected_labels_missing_in_curve_source",
                severity="warning",
                detail=str(missing_in_source),
            )

        extra_in_source = sorted(source_labels - present)
        if extra_in_source:
            logger.warning(
                f"{basename}: labels in centroids source ({centroid_source}) not present in segmentation: {extra_in_source}")
            record_issue(
                case_report["case_issues"],
                code="curve_source_labels_not_in_seg",
                severity="warning",
                detail=str(extra_in_source),
            )

    if bad_entries:
        logger.warning(f"{basename}: {bad_entries} bad JSON entries (missing/invalid label or X/Y/Z).")
        record_issue(
            case_report["case_issues"],
            code="bad_json_entries",
            severity="warning",
            value=int(bad_entries),
        )
    if dup_labels:
        logger.warning(f"{basename}: duplicate labels in JSON (ignored duplicates): {sorted(dup_labels)}")
        record_issue(
            case_report["case_issues"],
            code="duplicate_json_labels",
            severity="warning",
            detail=str(sorted(dup_labels)),
        )

    if not wanted:
        logger.warning(f"{basename}: no usable labels (expected&seg&curve_source empty). Skipping.")
        record_issue(case_report["case_issues"], code="no_usable_labels", severity="fatal")
        case_report["status"] = "skipped"
        return case_report

    curve = np.array([label_to_xyz[lab] for lab in curve_labels], dtype=np.float32)
    if effective_curve_anchor_mode == "labels_distance":
        curve, curve_fit_meta = fit_centerline_curve_world(
            curve,
            ct_aff,
            sample_step_mm=min(float(step_mm), 1.0),
            smooth_mm=effective_curve_smooth_mm,
            reject_outliers=bool(labels_distance_reject_outliers),
            seed_labels=curve_labels,
        )
        case_report["curve_fit"] = curve_fit_meta
        excluded_labels = curve_fit_meta.get("excluded_seed_labels") or []
        if excluded_labels:
            logger.warning(
                f"{basename}: labels_distance excluded seed labels from spline fit: {excluded_labels}. "
                f"Use default behavior without --labels_distance_reject_outliers to keep every anchor."
            )
            record_issue(
                case_report["case_issues"],
                code="labels_distance_seed_labels_excluded",
                severity="warning",
                detail=str(excluded_labels),
            )
    elif effective_curve_smooth_mm > 0.0:
        curve = smooth_curve_points(curve, zooms, smooth_mm=effective_curve_smooth_mm)

    curve = extend_curve(curve, curve_extend, (0, 0, 0),
                         (lbl_data.shape[0] - 1, lbl_data.shape[1] - 1, lbl_data.shape[2] - 1))
    if effective_basis_mode in {"auto", "stable"} and fix_curve_direction:
        curve = maybe_reverse_curve_for_superior(curve, ct_aff)

    case_report["curve_labels"] = [int(x) for x in curve_labels]

    ap, lr = straight_shape_ap_lr

    shape_for_lib = (ap, lr)

    try:
        if effective_basis_mode == "legacy":
            get_basis = get_local_basis_legacy
        elif effective_basis_mode == "stable":
            get_basis = make_get_local_basis_stable(direction_mat)
        else:
            lr_axis = infer_lr_axis_from_affine(ct_aff)
            get_basis = make_get_local_basis_auto(lr_axis)

        # spacing-aware straightening: step_mm is in millimeters, so input does NOT need to be pre-resampled to 1x1x1
        # In-plane sampling is 1 mm per pixel in the straightened cross-section by construction of the straighten grid.
        inter = Interpolator(curve, step=float(step_mm),
                           spacing=(float(zooms[0]), float(zooms[1]), float(zooms[2])),
                           get_local_basis=get_basis)

        if effective_basis_mode in {"auto", "stable"}:
            postprocess_basis_inplace(inter, direction_mat,
                                      force_axis2_right=True,
                                      force_axis1_posterior=True,
                                      enforce_continuity=True)

        if effective_slice_batch_size > 0:
            total_t = int(inter.knots.shape[0])
            ct_batches = []
            lbl_batches = []
            for t_start in range(0, total_t, effective_slice_batch_size):
                t_stop = min(total_t, t_start + effective_slice_batch_size)
                sample_grid = inter.get_grid(shape_for_lib, t_start=t_start, t_stop=t_stop)
                ct_batches.append(
                    inter.interpolate_along(
                        ct_data,
                        shape_for_lib,
                        order=1,
                        backend=effective_interp_backend,
                        gpu_device=int(gpu_device),
                        grid=sample_grid,
                    )
                )
                lbl_batches.append(
                    inter.interpolate_along(
                        lbl_data,
                        shape_for_lib,
                        order=0,
                        backend=effective_interp_backend,
                        gpu_device=int(gpu_device),
                        grid=sample_grid,
                    )
                )
            straight_ct = np.concatenate(ct_batches, axis=0)
            straight_lbl = np.concatenate(lbl_batches, axis=0)
        else:
            sample_grid = inter.get_grid(shape_for_lib)
            straight_ct = inter.interpolate_along(
                ct_data,
                shape_for_lib,
                order=1,
                backend=effective_interp_backend,
                gpu_device=int(gpu_device),
                grid=sample_grid,
            )
            straight_lbl = inter.interpolate_along(
                lbl_data,
                shape_for_lib,
                order=0,
                backend=effective_interp_backend,
                gpu_device=int(gpu_device),
                grid=sample_grid,
            )

        # The straighten library uses np.meshgrid default indexing='xy' and returns
        # (T, LR, AP) for shape=(AP, LR). Transpose to (T, AP, LR) downstream.
        straight_ct = np.transpose(straight_ct, (0, 2, 1))
        straight_lbl = np.transpose(straight_lbl, (0, 2, 1))
        straight_lbl = straight_lbl.astype(np.uint16, copy=False)

        # After transpose above, straightened volumes are (T, AP, LR)
        if straight_ct.shape[1] != ap or straight_ct.shape[2] != lr:
            logger.warning(f"  Unexpected straightened shape {straight_ct.shape}; expected (T,{ap},{lr}).")

    except Exception as e:
        logger.error(f"  Straightening failed: {e}")
        record_issue(case_report["case_issues"], code="straightening_failed", severity="fatal", detail=str(e))
        case_report["error"] = str(e)
        return case_report

    # ------------------------------------------------------------------
    # Optional lateral drift correction (second-pass in-plane centering)
    # ------------------------------------------------------------------
    # The main straightening aligns T with the spine axis but does NOT enforce
    # that every vertebra centroid lands at the same LR (and AP) position across
    # slices. For spines with residual lateral (scoliotic) curvature this causes
    # the spine to drift left/right in the straightened tube. Correct it by
    # measuring that per-slice drift and applying a smooth counter-shift.
    lateral_drift_meta: Dict[str, Any] = {"applied": False, "reason": "disabled"}
    if lateral_straighten:
        try:
            straight_ct, straight_lbl, lateral_drift_meta = correct_lateral_drift(
                straight_ct=straight_ct,
                straight_lbl=straight_lbl,
                step_mm=float(step_mm),
                smooth_mm=float(lateral_straighten_smooth_mm),
                correct_lr=True,
                correct_ap=False,   # AP is already well-handled by the main curve
            )
            if lateral_drift_meta.get("applied"):
                logger.info(
                    f"{basename}: lateral drift corrected — "
                    f"LR max drift {lateral_drift_meta.get('max_lr_drift_vox'):.1f} vox"
                )
        except Exception as e:
            logger.warning(f"{basename}: lateral drift correction failed (skipped): {e}")
            lateral_drift_meta = {"applied": False, "reason": f"exception: {e}"}
    case_report["lateral_drift_correction"] = lateral_drift_meta

    straight_lbl_raw = straight_lbl.copy()
    case_report["straight_shape_t_ap_lr"] = [int(x) for x in straight_lbl.shape]

    full_qc_by_label: Dict[int, Dict[str, Any]] = {}
    for lab in wanted:
        full_qc = analyze_full_volume_label_quality(
            input_lbl=lbl_data,
            straight_lbl_raw=straight_lbl_raw,
            lab=lab,
            input_zooms_xyz=zooms,
            step_mm=float(step_mm),
            max_edge_touch_fraction=float(max_full_edge_touch_fraction),
            min_volume_ratio=float(min_full_volume_ratio),
            max_volume_ratio=float(max_full_volume_ratio),
            edge_margin=1,
        )
        full_qc_by_label[int(lab)] = full_qc
        case_report["full_straightening_qc"].append(full_qc)
        if full_qc["issues"]:
            issue_msg = "; ".join(format_issue(x) for x in full_qc["issues"])
            logger.warning(f"{basename} L{lab}: full-volume QC {issue_msg}")

    # Depedicle
    straight_lbl = remove_spine_labels_after_split(straight_lbl, verbose=verbose)

    # Global disconnected-fragment cleanup (before any crop extraction).
    # This catches spillover artifacts that per-crop cleanup can miss.
    if clean_fragments:
        straight_lbl, removed_global = clean_disconnected_fragments_global(
            straight_lbl,
            size_ratio_threshold=fragment_size_ratio,
        )
        if removed_global:
            removed_str = ", ".join(f"L{l}(rm{c}comp/{v}vox)" for l, c, v in removed_global)
            logger.info(f"{os.path.basename(ct_path)}: cleaned global fragments [{removed_str}]")

    # Per-label global voxel counts for adaptive spillover cleanup in crops.
    global_label_counts = compute_label_counts(straight_lbl)
    global_label_bboxes = compute_label_bboxes(straight_lbl)

    # Full-volume mode: save straightened CT + segmentation once (no per-vertebra crops/masks).
    if full_volume:
        case_has_fatal_full_qc = any(bool(full_qc_by_label[int(lab)]["fatal"]) for lab in wanted)
        if case_has_fatal_full_qc and effective_problematic_action == "skip":
            case_report["status"] = "skipped"
            case_report["counts"]["saved"] = 0
            case_report["counts"]["skipped"] = int(len(wanted))
            case_report["skipped_labels"] = [int(x) for x in wanted]
            if verbose:
                logger.warning(f"{basename}: skipping full-volume save because QC marked the case as unsafe.")
            return case_report

        x_ct = straight_ct
        x_lbl = straight_lbl

        if full_volume_crop:
            # Center a fixed-size crop on the spine in straightened space.
            coords = np.argwhere(x_lbl != 0)
            if coords.size > 0:
                mins = coords.min(axis=0)
                maxs = coords.max(axis=0)
                if body_only_center:
                    center = (0.5 * float(mins[0] + maxs[0]),
                              float(np.percentile(coords[:, 1], 35)),
                              float(np.median(coords[:, 2])))
                else:
                    center = (0.5 * float(mins[0] + maxs[0]),
                              0.5 * float(mins[1] + maxs[1]),
                              0.5 * float(mins[2] + maxs[2]))
            else:
                center = (x_lbl.shape[0] * 0.5, x_lbl.shape[1] * 0.5, x_lbl.shape[2] * 0.5)

            if smart_crop:
                crop_starts, _ = plan_smart_crop_starts(
                    center_t_ap_lr=center,
                    size_t_ap_lr=crop_size_t_ap_lr,
                    source_shape_t_ap_lr=x_lbl.shape,
                    label_bboxes=global_label_bboxes,
                    label_counts=global_label_counts,
                    target_lab=None,
                    optimize_t_neighbors=True,
                )
                x_ct = extract_3d_volume_from_start(x_ct, crop_starts, crop_size_t_ap_lr)
                x_lbl = extract_3d_volume_from_start(x_lbl, crop_starts, crop_size_t_ap_lr)
            else:
                x_ct = extract_3d_volume(x_ct, center, crop_size_t_ap_lr)
                x_lbl = extract_3d_volume(x_lbl, center, crop_size_t_ap_lr)

        elif full_volume_fix_t:
            # Keep the tube cross-section (straight_shape) but normalize length along T to crop_size[0].
            dt = int(crop_size_t_ap_lr[0])
            coords = np.argwhere(x_lbl != 0)
            if coords.size > 0:
                t0 = int(coords[:, 0].min())
                t1 = int(coords[:, 0].max())
                t_center = 0.5 * float(t0 + t1)
            else:
                t_center = x_lbl.shape[0] * 0.5

            if body_only_center and coords.size > 0:
                center = (t_center,
                          float(np.percentile(coords[:, 1], 35)),
                          float(np.median(coords[:, 2])))
            else:
                center = (t_center, x_lbl.shape[1] * 0.5, x_lbl.shape[2] * 0.5)
            full_fix_size = (dt, x_lbl.shape[1], x_lbl.shape[2])
            if smart_crop:
                crop_starts, _ = plan_smart_crop_starts(
                    center_t_ap_lr=center,
                    size_t_ap_lr=full_fix_size,
                    source_shape_t_ap_lr=x_lbl.shape,
                    label_bboxes=global_label_bboxes,
                    label_counts=global_label_counts,
                    target_lab=None,
                    optimize_t_neighbors=True,
                )
                x_ct = extract_3d_volume_from_start(x_ct, crop_starts, full_fix_size)
                x_lbl = extract_3d_volume_from_start(x_lbl, crop_starts, full_fix_size)
            else:
                x_ct = extract_3d_volume(x_ct, center, full_fix_size)
                x_lbl = extract_3d_volume(x_lbl, center, full_fix_size)

        basename = os.path.basename(ct_path).replace(".nii.gz", "").replace(".nii", "")
        out_ct = os.path.join(output_folder, "CT", f"{basename}_straight{out_ext}")
        out_lbl = os.path.join(output_folder, "label", f"{basename}_straight{out_ext}")
        out_ct_windowed_hu = os.path.join(output_folder, "CT_windowed_hu", f"{basename}_straight_windowed_hu{out_ext}")

        if save_mode == "local":
            save_local_identity(x_ct, out_ct, dtype=np.float32)
            save_local_identity(x_lbl, out_lbl, dtype=np.uint16)
            if save_windowed_hu_ct:
                save_local_identity(denormalize_windowed_ct(x_ct, win_min, win_max), out_ct_windowed_hu, dtype=np.float32)
        else:
            save_true_ras_from_local(x_ct, out_ct, dtype=np.float32, flip_ap=True)
            save_true_ras_from_local(x_lbl, out_lbl, dtype=np.uint16, flip_ap=True)
            if save_windowed_hu_ct:
                save_true_ras_from_local(
                    denormalize_windowed_ct(x_ct, win_min, win_max),
                    out_ct_windowed_hu,
                    dtype=np.float32,
                    flip_ap=True,
                )

        if verbose:
            logger.info("  Saved full-volume outputs.")
        case_report["status"] = "warning" if any(full_qc_by_label[int(lab)]["issues"] for lab in wanted) else "ok"
        case_report["counts"]["saved"] = 1
        case_report["counts"]["skipped"] = 0
        case_report["saved_labels"] = [int(x) for x in wanted]
        return case_report

    saved = 0

    for lab in wanted:
        label_report: Dict[str, Any] = {
            "label": int(lab),
            "status": "pending",
            "issues": [],
            "full_qc": full_qc_by_label.get(int(lab), {}),
            "crop_qc": None,
            "center_t_ap_lr": None,
            "aoi_meta": None,
        }
        centroid_global = label_to_xyz[lab]
        c_local = inter.global_to_local(centroid_global, shape_for_lib)

        if qa_fast:
            qa_warn_local_coords(c_local, ap, lr, basename, lab, margin=2.0)

        t = float(c_local[0]) / float(step_mm)
        ap_c = float(c_local[1])
        lr_c = float(c_local[2])

        center = (t, ap_c, lr_c)

        if body_only_center:
            coords = np.argwhere(straight_lbl == lab)
            if coords.size > 0:
                center = (float(np.median(coords[:, 0])),
                          float(np.percentile(coords[:, 1], 35)),
                          float(np.median(coords[:, 2])))
        label_report["center_t_ap_lr"] = [float(center[0]), float(center[1]), float(center[2])]

        if smart_crop:
            crop_starts, crop_plan_meta = plan_smart_crop_starts(
                center_t_ap_lr=center,
                size_t_ap_lr=crop_size_t_ap_lr,
                source_shape_t_ap_lr=straight_lbl.shape,
                label_bboxes=global_label_bboxes,
                label_counts=global_label_counts,
                target_lab=lab,
                optimize_t_neighbors=True,
            )
            vol_ct = extract_3d_volume_from_start(straight_ct, crop_starts, crop_size_t_ap_lr)
            vol_lbl, crop_meta = extract_3d_volume_from_start(
                straight_lbl,
                crop_starts,
                crop_size_t_ap_lr,
                return_meta=True,
                meta_extra=crop_plan_meta,
            )
        else:
            vol_ct = extract_3d_volume(straight_ct, center, crop_size_t_ap_lr)
            vol_lbl, crop_meta = extract_3d_volume(straight_lbl, center, crop_size_t_ap_lr, return_meta=True)

        # --- Clean tiny end-of-spine fragments from this crop ---
        if clean_boundary_labels:
            vol_lbl, removed = clean_crop_boundary_labels(
                vol_lbl, target_lab=lab, all_labels=wanted,
                ratio_threshold=boundary_label_ratio,
            )
            if removed:
                removed_str = ", ".join(f"L{l}({v}vox)" for l, v in removed)
                logger.info(f"{basename} L{lab}: cleaned boundary_labels [{removed_str}]")

        # --- Clean disconnected fragments from ANY label in this crop ---
        if clean_fragments:
            vol_lbl, removed = clean_disconnected_label_fragments(
                vol_lbl, target_lab=lab,
                size_ratio_threshold=fragment_size_ratio,
            )
            if removed:
                removed_str = ", ".join(f"L{l}(rm{c}comp/{v}vox)" for l, c, v in removed)
                logger.info(f"{basename} L{lab}: cleaned fragments [{removed_str}]")

            # Additional robust pass: remove tiny edge spillover labels that can survive CC cleanup.
            vol_lbl, spill_removed = clean_tiny_label_spillover(
                vol_lbl,
                target_lab=lab,
                global_label_counts=global_label_counts,
                min_voxels=fragment_spill_min_voxels,
                global_ratio_threshold=fragment_spill_global_ratio,
                edge_margin_t=fragment_spill_edge_margin_t,
            )
            if spill_removed:
                removed_str = ", ".join(
                    f"L{l}({v}vox<thr{thr}|global{g})" for l, v, thr, g in spill_removed
                )
                logger.info(f"{basename} L{lab}: cleaned spillover [{removed_str}]")

        if int(aoi_padding) > 0:
            vol_ct, vol_lbl, aoi_meta = apply_crop_aoi(
                vol_ct=vol_ct,
                vol_lbl=vol_lbl,
                target_lab=lab,
                aoi_padding=int(aoi_padding),
                recenter=bool(aoi_recenter),
            )
            crop_meta["aoi"] = aoi_meta
            label_report["aoi_meta"] = aoi_meta
        else:
            label_report["aoi_meta"] = {
                "enabled": False,
                "padding": 0,
                "source_shape_t_ap_lr": [int(x) for x in vol_lbl.shape],
                "raw_label_envelope_ap_lr": None,
                "target_label_envelope_ap_lr": None,
                "aoi_bounds_ap_lr": {"ap": [0, int(vol_lbl.shape[1])], "lr": [0, int(vol_lbl.shape[2])]},
                "aoi_size_ap_lr": [int(vol_lbl.shape[1]), int(vol_lbl.shape[2])],
                "retained_volume_fraction": 1.0,
                "applied": False,
                "recenter_requested": bool(aoi_recenter),
                "recenter_applied": False,
                "placement_bounds_ap_lr": {"ap": [0, int(vol_lbl.shape[1])], "lr": [0, int(vol_lbl.shape[2])]},
                "reason": "disabled",
            }
            crop_meta["aoi"] = label_report["aoi_meta"]

        if qa:
            qa_warn_crop(vol_lbl, lab, basename)

        crop_qc = analyze_crop_quality(
            vol_lbl=vol_lbl,
            target_lab=lab,
            global_label_counts=global_label_counts,
            crop_meta=crop_meta,
            min_target_coverage=float(min_target_coverage),
            max_edge_touch_fraction=float(max_crop_edge_touch_fraction),
            edge_margin=1,
        )
        label_report["crop_qc"] = crop_qc
        label_report["issues"] = list(label_report["full_qc"].get("issues", [])) + list(crop_qc.get("issues", []))

        if label_report["issues"]:
            issue_msg = "; ".join(format_issue(x) for x in label_report["issues"])
            logger.warning(f"{basename} L{lab}: crop/full QC {issue_msg}")

        fatal_issue = any(str(x.get("severity")) == "fatal" for x in label_report["issues"])
        if fatal_issue and effective_problematic_action == "skip":
            label_report["status"] = "skipped"
            case_report["skipped_labels"].append(int(lab))
            case_report["labels"].append(label_report)
            continue

        vol_msk = extract_mask_volume(vol_lbl, lab, area_threshold=area_threshold)

        out_ct = os.path.join(output_folder, "CT", f"{basename}_{lab}{out_ext}")
        out_lbl = os.path.join(output_folder, "label", f"{basename}_{lab}{out_ext}")
        out_msk = os.path.join(output_folder, "mask_2d", f"{basename}_{lab}{out_ext}")
        out_ct_windowed_hu = os.path.join(output_folder, "CT_windowed_hu", f"{basename}_{lab}_windowed_hu{out_ext}")

        if save_mode == "local":
            save_local_identity(vol_ct, out_ct, dtype=np.float32)
            save_local_identity(vol_lbl, out_lbl, dtype=np.uint16)
            save_local_identity(vol_msk, out_msk, dtype=np.uint8)
            if save_windowed_hu_ct:
                save_local_identity(denormalize_windowed_ct(vol_ct, win_min, win_max), out_ct_windowed_hu, dtype=np.float32)
        else:
            save_true_ras_from_local(vol_ct, out_ct, dtype=np.float32, flip_ap=True)
            save_true_ras_from_local(vol_lbl, out_lbl, dtype=np.uint16, flip_ap=True)
            save_true_ras_from_local(vol_msk, out_msk, dtype=np.uint8, flip_ap=True)
            if save_windowed_hu_ct:
                save_true_ras_from_local(
                    denormalize_windowed_ct(vol_ct, win_min, win_max),
                    out_ct_windowed_hu,
                    dtype=np.float32,
                    flip_ap=True,
                )

        label_report["status"] = "saved"
        case_report["saved_labels"].append(int(lab))
        case_report["labels"].append(label_report)
        saved += 1

    if verbose:
        logger.info(f"  Saved {saved} vertebra crops.")
        if case_report["skipped_labels"]:
            logger.info(f"  Skipped unsafe labels: {case_report['skipped_labels']}")

    case_report["counts"]["saved"] = int(saved)
    case_report["counts"]["skipped"] = int(len(case_report["skipped_labels"]))
    if saved == 0 and len(wanted) > 0 and effective_problematic_action == "skip":
        case_report["status"] = "skipped"
    elif any(label_report["issues"] for label_report in case_report["labels"]):
        case_report["status"] = "warning"
    else:
        case_report["status"] = "ok"
    return case_report


# -----------------------------
# Patient map + path discovery
# -----------------------------

def build_patient_vertebrae_map(json_path: str):
    """
    Supports a JSON with nested category->patients mapping, where the keys look like:
    "patientid_20": ...
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    pmap = {}
    if isinstance(data, dict):
        for _, patients in data.items():
            if not isinstance(patients, dict):
                continue
            for key in patients.keys():
                if "_" not in key:
                    continue
                try:
                    pid, vid = key.rsplit("_", 1)
                    pmap.setdefault(pid, []).append(int(vid))
                except ValueError:
                    continue
    return pmap


def locate_patient_files(data_dir: str, patient_id: str):
    """
    Try direct and recursive layouts.

    Returns (ct_path, seg_path, json_path) where json_path may be None.
    """
    import glob

    def _exists_first(paths):
        for p in paths:
            if p and os.path.exists(p):
                return p
        return None

    def _is_nifti(p: str) -> bool:
        return p.endswith(".nii") or p.endswith(".nii.gz")

    def _is_seg_like(p: str) -> bool:
        n = os.path.basename(p).lower()
        # Be permissive: common tokens for segmentations/masks/labels
        return any(k in n for k in ["seg", "msk", "mask", "label"])

    # 1) Common case: data_dir/patient_id/<files>
    base = os.path.join(data_dir, patient_id)
    if os.path.isdir(base):
        ct = _exists_first([
            os.path.join(base, f"{patient_id}.nii.gz"),
            os.path.join(base, f"{patient_id}.nii"),
            os.path.join(base, f"{patient_id}_ct.nii.gz"),
            os.path.join(base, f"{patient_id}_ct.nii"),
            os.path.join(base, "ct.nii.gz"),
            os.path.join(base, "ct.nii"),
            os.path.join(base, "image.nii.gz"),
            os.path.join(base, "image.nii"),
        ])

        seg = _exists_first([
            os.path.join(base, f"{patient_id}_seg.nii.gz"),
            os.path.join(base, f"{patient_id}_seg.nii"),
            os.path.join(base, f"{patient_id}_msk.nii.gz"),
            os.path.join(base, f"{patient_id}_msk.nii"),
            os.path.join(base, f"{patient_id}_mask.nii.gz"),
            os.path.join(base, f"{patient_id}_mask.nii"),
            os.path.join(base, f"{patient_id}_label.nii.gz"),
            os.path.join(base, f"{patient_id}_label.nii"),
            os.path.join(base, "seg.nii.gz"),
            os.path.join(base, "seg.nii"),
            os.path.join(base, "mask.nii.gz"),
            os.path.join(base, "mask.nii"),
            os.path.join(base, "label.nii.gz"),
            os.path.join(base, "label.nii"),
        ])

        js = _exists_first([
            os.path.join(base, f"{patient_id}.json"),
            os.path.join(base, f"{patient_id}_ctd.json"),
            os.path.join(base, f"{patient_id}_centroids.json"),
        ])

        if js is None:
            cands = sorted(glob.glob(os.path.join(base, f"{patient_id}*.json")))
            if cands:
                js = cands[0]
            else:
                cands = sorted(glob.glob(os.path.join(base, "*.json")))
                if cands:
                    js = cands[0]

        if ct is not None and seg is not None:
            return ct, seg, js

    # 2) Recursive: find a CT NIfTI anywhere under data_dir
    nifti = sorted(glob.glob(os.path.join(data_dir, "**", f"{patient_id}*.nii*"), recursive=True))
    nifti = [p for p in nifti if _is_nifti(p)]
    ct = None
    if nifti:
        # Prefer a non-seg-like file as CT
        ct_cands = [p for p in nifti if not _is_seg_like(p)]
        ct = ct_cands[0] if ct_cands else nifti[0]

    # 3) If no NIfTI with patient_id in the filename, try folders named patient_id
    if ct is None:
        folders = sorted(glob.glob(os.path.join(data_dir, "**", patient_id), recursive=True))
        for folder in folders:
            if not os.path.isdir(folder):
                continue
            ct2 = _exists_first([
                os.path.join(folder, f"{patient_id}.nii.gz"),
                os.path.join(folder, f"{patient_id}.nii"),
                os.path.join(folder, "ct.nii.gz"),
                os.path.join(folder, "ct.nii"),
                os.path.join(folder, "image.nii.gz"),
                os.path.join(folder, "image.nii"),
            ])
            seg2 = _exists_first([
                os.path.join(folder, f"{patient_id}_seg.nii.gz"),
                os.path.join(folder, f"{patient_id}_seg.nii"),
                os.path.join(folder, f"{patient_id}_msk.nii.gz"),
                os.path.join(folder, f"{patient_id}_msk.nii"),
                os.path.join(folder, f"{patient_id}_mask.nii.gz"),
                os.path.join(folder, f"{patient_id}_mask.nii"),
                os.path.join(folder, f"{patient_id}_label.nii.gz"),
                os.path.join(folder, f"{patient_id}_label.nii"),
                os.path.join(folder, "seg.nii.gz"),
                os.path.join(folder, "seg.nii"),
                os.path.join(folder, "mask.nii.gz"),
                os.path.join(folder, "mask.nii"),
                os.path.join(folder, "label.nii.gz"),
                os.path.join(folder, "label.nii"),
            ])

            js2 = _exists_first([
                os.path.join(folder, f"{patient_id}.json"),
                os.path.join(folder, f"{patient_id}_ctd.json"),
                os.path.join(folder, f"{patient_id}_centroids.json"),
            ])
            if js2 is None:
                cands = sorted(glob.glob(os.path.join(folder, f"{patient_id}*.json")))
                if cands:
                    js2 = cands[0]
                else:
                    cands = sorted(glob.glob(os.path.join(folder, "*.json")))
                    if cands:
                        js2 = cands[0]

            if ct2 is not None and seg2 is not None:
                return ct2, seg2, js2

        return None, None, None

    folder = os.path.dirname(ct)

    seg = _exists_first([
        os.path.join(folder, f"{patient_id}_seg.nii.gz"),
        os.path.join(folder, f"{patient_id}_seg.nii"),
        os.path.join(folder, f"{patient_id}_msk.nii.gz"),
        os.path.join(folder, f"{patient_id}_msk.nii"),
        os.path.join(folder, f"{patient_id}_mask.nii.gz"),
        os.path.join(folder, f"{patient_id}_mask.nii"),
        os.path.join(folder, f"{patient_id}_label.nii.gz"),
        os.path.join(folder, f"{patient_id}_label.nii"),
        os.path.join(folder, "seg.nii.gz"),
        os.path.join(folder, "seg.nii"),
        os.path.join(folder, "mask.nii.gz"),
        os.path.join(folder, "mask.nii"),
        os.path.join(folder, "label.nii.gz"),
        os.path.join(folder, "label.nii"),
    ])

    if seg is None:
        # Any seg-like NIfTI in the same folder
        cands = sorted([p for p in glob.glob(os.path.join(folder, "*.nii*"))
                        if _is_nifti(p) and _is_seg_like(p)])
        if cands:
            pid_cands = [p for p in cands if patient_id.lower() in os.path.basename(p).lower()]
            seg = pid_cands[0] if pid_cands else cands[0]

    js = _exists_first([
        os.path.join(folder, f"{patient_id}.json"),
        os.path.join(folder, f"{patient_id}_ctd.json"),
        os.path.join(folder, f"{patient_id}_centroids.json"),
    ])
    if js is None:
        cands = sorted(glob.glob(os.path.join(folder, f"{patient_id}*.json")))
        if cands:
            js = cands[0]
        else:
            cands = sorted(glob.glob(os.path.join(folder, "*.json")))
            if cands:
                js = cands[0]

    return ct, seg, js


def _strip_nii_ext(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return os.path.splitext(name)[0]


def discover_cases_in_directory(data_dir: str):
    """
    Auto-discover cases by scanning data_dir for CT + segmentation pairs.

    CT candidate: any .nii/.nii.gz that is not seg-like (name does not contain seg/msk/mask/label).
    Seg candidate: in the same folder, try <ct_stem>_{seg,msk,mask,label}.nii[.gz], else any seg-like NIfTI.

    Yields tuples: (case_id, ct_path, seg_path, json_path_or_None)
    """
    import glob

    def _is_nifti(p: str) -> bool:
        return p.endswith(".nii") or p.endswith(".nii.gz")

    def _is_seg_like(p: str) -> bool:
        n = os.path.basename(p).lower()
        return any(k in n for k in ["seg", "msk", "mask", "label"])

    seen_ct = set()

    for ct in sorted(glob.glob(os.path.join(data_dir, "**", "*.nii*"), recursive=True)):
        if not _is_nifti(ct):
            continue
        if _is_seg_like(ct):
            continue
        if ct in seen_ct:
            continue

        folder = os.path.dirname(ct)
        stem = _strip_nii_ext(os.path.basename(ct))

        seg = None
        for suf in ["_seg", "_msk", "_mask", "_label"]:
            for ext in [".nii.gz", ".nii"]:
                cand = os.path.join(folder, stem + suf + ext)
                if os.path.exists(cand):
                    seg = cand
                    break
            if seg is not None:
                break

        if seg is None:
            cands = sorted([p for p in glob.glob(os.path.join(folder, "*.nii*"))
                            if _is_nifti(p) and _is_seg_like(p)])
            if cands:
                stem_cands = [p for p in cands if stem.lower() in os.path.basename(p).lower()]
                seg = stem_cands[0] if stem_cands else cands[0]

        if seg is None:
            continue

        js = None
        for ext in [".json"]:
            cand = os.path.join(folder, stem + ext)
            if os.path.exists(cand):
                js = cand
                break
        if js is None:
            cands = sorted(glob.glob(os.path.join(folder, stem + "*.json")))
            if cands:
                js = cands[0]

        seen_ct.add(ct)
        yield stem, ct, seg, js


def build_processing_summary(args: argparse.Namespace,
                             case_reports: List[Dict[str, Any]],
                             total_work_items: int) -> Dict[str, Any]:
    status_counts: Dict[str, int] = {}
    problematic_cases: List[str] = []
    effective_problematic_action = str(args.problematic_action or ("skip" if args.safe_mode else "warn"))

    for report in case_reports:
        status = str(report.get("status", "unknown"))
        status_counts[status] = int(status_counts.get(status, 0)) + 1
        if status not in {"ok"}:
            problematic_cases.append(str(report.get("case_id", "unknown")))

    return {
        "created_at": datetime.now().isoformat(),
        "command": str(getattr(args, "command", "")),
        "argv": list(getattr(args, "argv", [])),
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "total_work_items": int(total_work_items),
        "status_counts": status_counts,
        "problematic_cases": sorted(problematic_cases),
        "settings": {
            "safe_mode": bool(args.safe_mode),
            "basis_mode": str(args.basis_mode),
            "curve_anchor_mode": str(args.curve_anchor_mode),
            "curve_smooth_mm": float(args.curve_smooth_mm),
            "labels_distance_reject_outliers": bool(getattr(args, "labels_distance_reject_outliers", False)),
            "interp_backend": str(args.interp_backend),
            "gpu_device": int(args.gpu_device),
            "slice_batch_size": int(args.slice_batch_size),
            "num_workers_requested": int(getattr(args, "num_workers", 1)),
            "num_workers_used": int(getattr(args, "effective_num_workers", getattr(args, "num_workers", 1))),
            "save_windowed_hu_ct": bool(args.save_windowed_hu_ct),
            "problematic_action": effective_problematic_action,
            "smart_crop": bool(args.smart_crop),
            "aoi_padding": int(max(0, args.aoi_padding)),
            "aoi_recenter": bool(args.aoi_recenter),
            "min_target_coverage": float(args.min_target_coverage),
            "max_crop_edge_touch_fraction": float(args.max_crop_edge_touch_fraction),
            "max_full_edge_touch_fraction": float(args.max_full_edge_touch_fraction),
            "min_full_volume_ratio": float(args.min_full_volume_ratio),
            "max_full_volume_ratio": float(args.max_full_volume_ratio),
            "straight_shape": [int(x) for x in args.straight_shape],
            "crop_size": [int(x) for x in args.crop_size],
            "step_mm": float(args.step_mm),
        },
        "cases": case_reports,
    }


def build_processing_summary_text(summary: Dict[str, Any]) -> str:
    lines = [
        f"created_at: {summary.get('created_at')}",
        f"command: {summary.get('command')}",
        f"data_dir: {summary.get('data_dir')}",
        f"output_dir: {summary.get('output_dir')}",
        f"total_work_items: {summary.get('total_work_items')}",
        f"status_counts: {summary.get('status_counts')}",
    ]

    for case in summary.get("cases", []):
        status = str(case.get("status", "unknown"))
        if status == "ok":
            continue

        counts = case.get("counts", {})
        lines.append("")
        lines.append(
            f"{case.get('case_id', 'unknown')}: status={status} "
            f"requested={counts.get('requested', 0)} "
            f"saved={counts.get('saved', 0)} "
            f"skipped={counts.get('skipped', 0)}"
        )

        case_issues = case.get("case_issues", [])
        if case_issues:
            lines.append("  case_issues: " + "; ".join(format_issue(issue) for issue in case_issues))

        for label_report in case.get("labels", []):
            issues = label_report.get("issues", [])
            aoi_meta = label_report.get("aoi_meta") or {}
            aoi_suffix = ""
            if aoi_meta.get("enabled", False):
                aoi_suffix = (
                    f" aoi={aoi_meta.get('reason')} "
                    f"retain={float(aoi_meta.get('retained_volume_fraction', 1.0)):.3f}"
                )
                if aoi_meta.get("recenter_applied", False):
                    aoi_suffix += " recentered=yes"
            if not issues:
                continue
            lines.append(
                f"  L{label_report.get('label')}: status={label_report.get('status')} "
                + "; ".join(format_issue(issue) for issue in issues)
                + aoi_suffix
            )

    return "\n".join(lines) + "\n"


def write_processing_summary(output_dir: str, summary: Dict[str, Any]) -> Tuple[str, str]:
    report_dir = Path(output_dir) / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    json_path = report_dir / "straightening_summary.json"
    txt_path = report_dir / "straightening_summary.txt"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    txt_path.write_text(build_processing_summary_text(summary), encoding="utf-8")
    return str(json_path), str(txt_path)


def resolve_num_workers(num_workers: int, total_items: int, interp_backend: str, gpu_device: int) -> Tuple[int, str]:
    """Resolve requested worker count while avoiding unsafe GPU oversubscription."""
    total_items = int(max(0, total_items))
    requested = int(num_workers)
    if requested < 0:
        raise ValueError("--num_workers must be >= 0")
    if total_items <= 1:
        return 1, "single item"

    workers = (os.cpu_count() or 1) if requested == 0 else requested
    workers = int(max(1, min(workers, total_items)))

    effective_backend = resolve_interp_backend(str(interp_backend), int(gpu_device))
    if effective_backend == "gpu" and workers > 1:
        return 1, "gpu backend resolved; forcing serial processing to avoid CUDA memory/device contention"
    return workers, "requested"
