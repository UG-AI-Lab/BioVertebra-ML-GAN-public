from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, io_orientation, ornt_transform
from scipy import ndimage as ndi

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_: object):
        return iterable

DEFAULT_OUTPUT_ROOT = "BODY_ONLY_FROM_LABELS"
DEFAULT_REPORT_DIRNAME = "_reports"
DEFAULT_TS_CMD = "TotalSegmentator"


@dataclass
class SubjectJob:
    subject_id: str
    source_dir: Path
    ct_path: Path | None
    seg_path: Path
    output_mode: str
    output_dir: Path
    output_ct_path: Path | None
    output_seg_path: Path


@dataclass
class SubjectResult:
    subject_id: str
    status: str
    source_seg: str
    output_seg: str
    elapsed_seconds: float
    retained_voxel_ratio: float | None
    direct_body_coverage: float | None
    cleanup_removed_voxels: int | None
    message: str
    original_voxels: int | None = None
    output_voxels: int | None = None
    input_label_count: int | None = None
    output_label_count: int | None = None
    dropped_labels: str = ""
    low_retained_labels: str = ""
    min_label_retained_ratio: float | None = None
    median_label_retained_ratio: float | None = None
    max_label_retained_ratio: float | None = None
    qa_status: str = ""


def resolve_totalsegmentator_command(raw_command: str) -> str:
    if os.path.isabs(raw_command) and Path(raw_command).exists():
        return raw_command

    resolved = shutil.which(raw_command)
    if resolved:
        return resolved

    python_path = Path(sys.executable).resolve()
    candidate_paths = [
        python_path.parent / "Scripts" / f"{raw_command}.exe",
        python_path.parent / "Scripts" / raw_command,
        python_path.parent / f"{raw_command}.exe",
        python_path.parent / raw_command,
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return str(candidate)

    raise FileNotFoundError(
        f"Could not resolve TotalSegmentator command '{raw_command}'. "
        "Run this script inside the correct environment or pass --totalsegmentator-cmd."
    )


def load_default_license_number() -> str | None:
    config_path = Path.home() / ".totalsegmentator" / "config.json"
    if not config_path.exists():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    license_number = config.get("license_number")
    return license_number or None


def strip_nifti_suffix(filename: str) -> str:
    if filename.endswith(".nii.gz"):
        return filename[:-7]
    if filename.endswith(".nii"):
        return filename[:-4]
    return Path(filename).stem


def append_postfix_to_nifti_name(filename: str, postfix: str) -> str:
    base = strip_nifti_suffix(filename)
    if filename.endswith(".nii.gz"):
        return f"{base}{postfix}.nii.gz"
    if filename.endswith(".nii"):
        return f"{base}{postfix}.nii"
    return f"{base}{postfix}{Path(filename).suffix}"


def derive_subject_id(seg_path: Path, seg_suffix: str) -> str:
    if seg_path.name.endswith(seg_suffix):
        return seg_path.name[: -len(seg_suffix)]
    return strip_nifti_suffix(seg_path.name)


def build_output_paths(
    subject_id: str,
    source_dir: Path,
    seg_path: Path,
    ct_path: Path | None,
    output_mode: str,
    output_root: Path,
    output_postfix: str,
) -> tuple[Path, Path | None, Path]:
    if output_mode == "mirrored_dataset":
        output_dir = output_root / subject_id
        output_ct_path = output_dir / ct_path.name if ct_path is not None else None
        output_seg_path = output_dir / seg_path.name
        return output_dir, output_ct_path, output_seg_path

    output_dir = source_dir
    output_ct_path = None
    output_seg_path = source_dir / append_postfix_to_nifti_name(seg_path.name, output_postfix)
    return output_dir, output_ct_path, output_seg_path


def find_subject_jobs(
    input_root: Path,
    output_root: Path,
    seg_suffix: str,
    output_mode: str,
    output_postfix: str,
    input_seg: Path | None = None,
    input_ct: Path | None = None,
) -> list[SubjectJob]:
    jobs: list[SubjectJob] = []
    if input_seg is not None:
        subject_id = derive_subject_id(input_seg, seg_suffix)
        source_dir = input_seg.parent
        ct_path = input_ct
        if ct_path is None:
            candidate_ct = source_dir / f"{subject_id}.nii.gz"
            ct_path = candidate_ct if candidate_ct.exists() else None
        output_dir, output_ct_path, output_seg_path = build_output_paths(
            subject_id=subject_id,
            source_dir=source_dir,
            seg_path=input_seg,
            ct_path=ct_path,
            output_mode=output_mode,
            output_root=output_root,
            output_postfix=output_postfix,
        )
        return [
            SubjectJob(
                subject_id=subject_id,
                source_dir=source_dir,
                ct_path=ct_path,
                seg_path=input_seg,
                output_mode=output_mode,
                output_dir=output_dir,
                output_ct_path=output_ct_path,
                output_seg_path=output_seg_path,
            )
        ]

    for seg_path in sorted(input_root.glob(f"*{seg_suffix}")):
        if not seg_path.is_file():
            continue
        subject_id = derive_subject_id(seg_path, seg_suffix)
        source_dir = input_root
        ct_path = input_root / f"{subject_id}.nii.gz"
        if not ct_path.exists():
            ct_path = input_root / f"{subject_id}.nii"
        output_dir, output_ct_path, output_seg_path = build_output_paths(
            subject_id=subject_id,
            source_dir=source_dir,
            seg_path=seg_path,
            ct_path=ct_path if ct_path.exists() else None,
            output_mode=output_mode,
            output_root=output_root,
            output_postfix=output_postfix,
        )
        jobs.append(
            SubjectJob(
                subject_id=subject_id,
                source_dir=source_dir,
                ct_path=ct_path if ct_path.exists() else None,
                seg_path=seg_path,
                output_mode=output_mode,
                output_dir=output_dir,
                output_ct_path=output_ct_path,
                output_seg_path=output_seg_path,
            )
        )

    for subject_dir in sorted(p for p in input_root.iterdir() if p.is_dir()):
        subject_id = subject_dir.name
        seg_path = subject_dir / f"{subject_id}{seg_suffix}"
        if not seg_path.exists():
            continue
        ct_path = subject_dir / f"{subject_id}.nii.gz"
        output_dir, output_ct_path, output_seg_path = build_output_paths(
            subject_id=subject_id,
            source_dir=subject_dir,
            seg_path=seg_path,
            ct_path=ct_path if ct_path.exists() else None,
            output_mode=output_mode,
            output_root=output_root,
            output_postfix=output_postfix,
        )
        jobs.append(
            SubjectJob(
                subject_id=subject_id,
                source_dir=subject_dir,
                ct_path=ct_path if ct_path.exists() else None,
                seg_path=seg_path,
                output_mode=output_mode,
                output_dir=output_dir,
                output_ct_path=output_ct_path,
                output_seg_path=output_seg_path,
            )
        )
    return jobs


def ensure_clean_output_dir(output_dir: Path, overwrite: bool) -> None:
    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def prepare_output_target(job: SubjectJob, overwrite: bool) -> None:
    if job.output_mode == "mirrored_dataset":
        ensure_clean_output_dir(job.output_dir, overwrite=overwrite)
        return

    job.output_seg_path.parent.mkdir(parents=True, exist_ok=True)


def resolve_run_base_dir(args: Any) -> Path:
    if getattr(args, "output_root", None) is not None:
        return args.output_root.resolve()
    if getattr(args, "input_seg", None) is not None and args.output_mode == "mirrored_dataset":
        return (args.input_seg.parent / DEFAULT_OUTPUT_ROOT).resolve()
    if getattr(args, "input_seg", None) is not None:
        return args.input_seg.parent.resolve()
    if args.output_mode == "mirrored_dataset":
        return (args.input_root / DEFAULT_OUTPUT_ROOT).resolve()
    return args.input_root.resolve()


def validate_jobs(jobs: list[SubjectJob]) -> None:
    for job in jobs:
        if job.output_mode == "mirrored_dataset":
            if job.output_dir.resolve() == job.source_dir.resolve():
                raise ValueError(
                    f"Output directory would overwrite the source folder for {job.subject_id}: {job.output_dir}"
                )
        else:
            if job.output_seg_path.resolve() == job.seg_path.resolve():
                raise ValueError(
                    f"Sibling-file output path must differ from the input segmentation for {job.subject_id}: "
                    f"{job.output_seg_path}"
                )


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, num = ndi.label(mask)
    if num <= 1:
        return mask
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == np.argmax(sizes)


def cleanup_label_fragments(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    min_near_fragment_mm3: float,
    min_large_fragment_ratio: float,
    max_gap_mm: float,
) -> tuple[np.ndarray, int]:
    structure = ndi.generate_binary_structure(3, 1)
    labeled, num = ndi.label(mask, structure=structure)
    if num <= 1:
        return mask, 0

    voxel_volume_mm3 = float(np.prod(spacing_mm))
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    main_component_id = int(np.argmax(sizes))
    main_component_voxels = int(sizes[main_component_id])
    if main_component_voxels == 0:
        return np.zeros_like(mask, dtype=bool), int(np.count_nonzero(mask))

    main_component = labeled == main_component_id
    main_component_volume_mm3 = main_component_voxels * voxel_volume_mm3
    distance_to_main = ndi.distance_transform_edt(~main_component, sampling=spacing_mm)

    keep_component_ids = {main_component_id}
    removed_voxels = 0
    for component_id in range(1, num + 1):
        if component_id == main_component_id or sizes[component_id] == 0:
            continue
        component_voxels = int(sizes[component_id])
        component_volume_mm3 = component_voxels * voxel_volume_mm3
        component_mask = labeled == component_id
        min_gap_to_main_mm = float(distance_to_main[component_mask].min())

        keep_component = (
            component_volume_mm3 >= main_component_volume_mm3 * min_large_fragment_ratio
            or (
                component_volume_mm3 >= min_near_fragment_mm3
                and min_gap_to_main_mm <= max_gap_mm
            )
        )
        if keep_component:
            keep_component_ids.add(component_id)
        else:
            removed_voxels += component_voxels

    cleaned_mask = np.isin(labeled, list(keep_component_ids))
    return cleaned_mask, removed_voxels


def cleanup_multilabel_body_segmentation(
    seg: np.ndarray,
    spacing_mm: tuple[float, float, float],
    cleanup_mode: str,
    min_near_fragment_mm3: float,
    min_large_fragment_ratio: float,
    max_gap_mm: float,
) -> tuple[np.ndarray, int]:
    if cleanup_mode == "off":
        return seg, 0

    cleaned = np.zeros_like(seg)
    total_removed_voxels = 0
    for label_value in sorted(int(label) for label in np.unique(seg) if label > 0):
        cleaned_mask, removed_voxels = cleanup_label_fragments(
            mask=seg == label_value,
            spacing_mm=spacing_mm,
            min_near_fragment_mm3=min_near_fragment_mm3,
            min_large_fragment_ratio=min_large_fragment_ratio,
            max_gap_mm=max_gap_mm,
        )
        cleaned[cleaned_mask] = label_value
        total_removed_voxels += removed_voxels
    return cleaned, total_removed_voxels


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm < 1e-8:
        return np.zeros_like(vector)
    return vector / norm


def voxel_to_world(affine: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    ijk_h = np.c_[ijk, np.ones((ijk.shape[0], 1), dtype=np.float64)]
    xyz_h = ijk_h @ affine.T
    return xyz_h[:, :3]


def compute_label_centroids_world(seg: np.ndarray, affine: np.ndarray, labels: list[int]) -> dict[int, np.ndarray]:
    centroids: dict[int, np.ndarray] = {}
    for label_value in labels:
        ijk = np.argwhere(seg == label_value)
        centroids[label_value] = voxel_to_world(affine, ijk).mean(axis=0)
    return centroids


def compute_local_axes(
    label_index: int,
    labels: list[int],
    centroids: dict[int, np.ndarray],
    points_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    current_label = labels[label_index]
    current_centroid = centroids[current_label]

    if label_index == 0:
        superior_axis = centroids[labels[min(1, len(labels) - 1)]] - current_centroid
    elif label_index == len(labels) - 1:
        superior_axis = current_centroid - centroids[labels[label_index - 1]]
    else:
        superior_axis = centroids[labels[label_index + 1]] - centroids[labels[label_index - 1]]
    superior_axis = normalize(superior_axis)

    anterior_global = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    anterior_axis = anterior_global - np.dot(anterior_global, superior_axis) * superior_axis
    if np.linalg.norm(anterior_axis) < 1e-6:
        centered = points_world - current_centroid
        projected = centered - np.outer(centered @ superior_axis, superior_axis)
        _, _, vh = np.linalg.svd(projected, full_matrices=False)
        anterior_axis = vh[0]
    anterior_axis = normalize(anterior_axis)
    return superior_axis, anterior_axis


def select_seed_component(
    mask: np.ndarray,
    ijk: np.ndarray,
    lr_coords: np.ndarray,
    ap_coords: np.ndarray,
    affine: np.ndarray,
    centroid_world: np.ndarray,
    anterior_axis: np.ndarray,
) -> np.ndarray:
    lr_threshold = float(np.quantile(np.abs(lr_coords), 0.35))
    central_mask = np.zeros_like(mask, dtype=bool)
    central_mask[tuple(ijk[np.abs(lr_coords) <= lr_threshold].T)] = True
    if np.count_nonzero(central_mask) < 100:
        central_mask = np.zeros_like(mask, dtype=bool)
        central_mask[tuple(ijk[np.abs(lr_coords) <= np.quantile(np.abs(lr_coords), 0.5)].T)] = True

    labeled, num = ndi.label(central_mask)
    if num == 0:
        return central_mask

    best_component = None
    best_score = None
    for component_id in range(1, num + 1):
        component = labeled == component_id
        component_ijk = np.argwhere(component)
        component_xyz = voxel_to_world(affine, component_ijk)
        component_ap = (component_xyz - centroid_world) @ anterior_axis
        score = (float(component_ap.mean()), int(component.sum()))
        if best_score is None or score > best_score:
            best_score = score
            best_component = component
    return best_component if best_component is not None else central_mask


def find_local_ap_cut(
    ap_values: np.ndarray,
    min_anterior_fraction: float,
    min_posterior_fraction: float,
    gaussian_sigma: float,
) -> float | None:
    if ap_values.size < 50:
        return None

    ap_min = float(ap_values.min())
    ap_max = float(ap_values.max())
    edges = np.arange(ap_min, ap_max + 1.0, 1.0, dtype=np.float64)
    if edges.size < 4:
        return None

    hist, _ = np.histogram(ap_values, bins=edges)
    hist_smooth = ndi.gaussian_filter1d(hist.astype(np.float32), sigma=gaussian_sigma)
    total = int(hist.sum())
    cumulative = np.cumsum(hist)
    centers = (edges[:-1] + edges[1:]) / 2.0

    best_cut = None
    best_score = None
    for index in range(1, len(hist) - 1):
        posterior = int(cumulative[index - 1])
        anterior = total - posterior
        if anterior < min_anterior_fraction * total:
            continue
        if posterior < min_posterior_fraction * total:
            continue
        score = float(hist_smooth[index])
        if best_score is None or score < best_score:
            best_score = score
            best_cut = float(centers[index])
    return best_cut


def mask_from_keep(shape: tuple[int, int, int], ijk: np.ndarray, keep: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    if np.any(keep):
        mask[tuple(ijk[keep].T)] = True
    return mask


def build_seed_boundary_candidate(
    shape: tuple[int, int, int],
    full_mask: np.ndarray,
    seed_mask: np.ndarray,
    ijk: np.ndarray,
    si_coords: np.ndarray,
    ap_coords: np.ndarray,
    si_bin_size_mm: float,
    gaussian_sigma: float,
    posterior_margin_mm: float = 1.0,
) -> np.ndarray:
    seed_ijk = np.argwhere(seed_mask)
    if seed_ijk.size == 0:
        return np.zeros(shape, dtype=bool)

    seed_index_mask = seed_mask[tuple(ijk.T)]
    seed_si = si_coords[seed_index_mask]
    seed_ap = ap_coords[seed_index_mask]
    slab_indices_seed = np.floor((seed_si - seed_si.min()) / max(si_bin_size_mm, 1e-3)).astype(int)
    slab_cuts = np.full(int(slab_indices_seed.max()) + 1, np.nan, dtype=np.float64)
    for slab_index in range(len(slab_cuts)):
        slab_ap = seed_ap[slab_indices_seed == slab_index]
        if slab_ap.size >= 5:
            slab_cuts[slab_index] = float(slab_ap.min()) - posterior_margin_mm

    valid = np.where(~np.isnan(slab_cuts))[0]
    if valid.size == 0:
        voxel_cut = np.full(ap_coords.shape, np.percentile(seed_ap, 5.0), dtype=np.float64)
    else:
        slab_cuts = np.interp(np.arange(len(slab_cuts)), valid, slab_cuts[valid])
        slab_cuts = ndi.gaussian_filter1d(slab_cuts, sigma=gaussian_sigma)
        slab_indices = np.floor((si_coords - seed_si.min()) / max(si_bin_size_mm, 1e-3)).astype(int)
        slab_indices = np.clip(slab_indices, 0, len(slab_cuts) - 1)
        voxel_cut = slab_cuts[slab_indices]

    allowed = mask_from_keep(shape, ijk, ap_coords >= voxel_cut) & full_mask
    labeled, num = ndi.label(allowed)
    if num == 0:
        return allowed

    seed_labels = np.unique(labeled[seed_mask])
    seed_labels = seed_labels[seed_labels > 0]
    candidate = np.isin(labeled, seed_labels)
    candidate = ndi.binary_fill_holes(candidate)
    candidate &= full_mask
    return candidate


def build_adaptive_candidate(
    shape: tuple[int, int, int],
    full_mask: np.ndarray,
    ijk: np.ndarray,
    si_coords: np.ndarray,
    ap_coords: np.ndarray,
    min_anterior_fraction: float,
    min_posterior_fraction: float,
    gaussian_sigma: float,
    si_bin_size_mm: float,
    fallback_anterior_percentile: float,
) -> np.ndarray:
    slab_indices = np.floor((si_coords - si_coords.min()) / max(si_bin_size_mm, 1e-3)).astype(int)
    slab_cuts = np.full(int(slab_indices.max()) + 1, np.nan, dtype=np.float64)
    for slab_index in range(len(slab_cuts)):
        slab_mask = slab_indices == slab_index
        if np.count_nonzero(slab_mask) == 0:
            continue
        slab_cuts[slab_index] = find_local_ap_cut(
            ap_values=ap_coords[slab_mask],
            min_anterior_fraction=min_anterior_fraction,
            min_posterior_fraction=min_posterior_fraction,
            gaussian_sigma=gaussian_sigma,
        )

    valid = np.where(~np.isnan(slab_cuts))[0]
    if valid.size > 0:
        slab_cuts = np.interp(np.arange(len(slab_cuts)), valid, slab_cuts[valid])
        slab_cuts = ndi.gaussian_filter1d(slab_cuts, sigma=gaussian_sigma)
        voxel_cut = slab_cuts[slab_indices]
    else:
        voxel_cut = np.full(ap_coords.shape, np.percentile(ap_coords, fallback_anterior_percentile), dtype=np.float64)

    candidate = mask_from_keep(shape, ijk, ap_coords >= voxel_cut)
    candidate = keep_largest_component(candidate)
    candidate = ndi.binary_fill_holes(candidate)
    candidate &= full_mask
    return candidate


def candidate_score(candidate: np.ndarray, full_mask: np.ndarray, seed_mask: np.ndarray, ap_coords: np.ndarray, ijk: np.ndarray) -> float:
    if not np.any(candidate):
        return -1e9

    candidate_ijk = np.argwhere(candidate)
    bbox = candidate_ijk.max(axis=0) - candidate_ijk.min(axis=0) + 1
    compactness = float(candidate.sum()) / float(np.prod(bbox))
    retained_ratio = float(candidate.sum()) / float(full_mask.sum())
    seed_overlap = float(np.count_nonzero(candidate & seed_mask)) / float(np.count_nonzero(seed_mask) or 1)

    keep = candidate[tuple(ijk.T)]
    candidate_ap = ap_coords[keep]
    posterior_extent = float(candidate_ap.min()) if candidate_ap.size else -1e6
    mean_ap = float(candidate_ap.mean()) if candidate_ap.size else -1e6

    return (
        3.0 * seed_overlap
        + 2.5 * compactness
        + 0.02 * mean_ap
        + 0.02 * posterior_extent
        - abs(retained_ratio - 0.62)
    )


def derive_body_only_segmentation(
    seg_img: nib.Nifti1Image,
    min_anterior_fraction: float,
    min_posterior_fraction: float,
    gaussian_sigma: float,
    si_bin_size_mm: float,
    fallback_anterior_percentile: float,
) -> tuple[np.ndarray, float]:
    canonical_img = nib.as_closest_canonical(seg_img)
    canonical_seg = np.asanyarray(canonical_img.dataobj)
    canonical_out = np.zeros_like(canonical_seg, dtype=canonical_seg.dtype)

    labels = [int(label) for label in np.unique(canonical_seg) if label > 0]
    centroids = compute_label_centroids_world(canonical_seg, canonical_img.affine, labels)
    for label_index, label_value in enumerate(labels):
        mask = canonical_seg == label_value
        ijk = np.argwhere(mask)
        if ijk.size == 0:
            continue

        points_world = voxel_to_world(canonical_img.affine, ijk)
        superior_axis, anterior_axis = compute_local_axes(
            label_index=label_index,
            labels=labels,
            centroids=centroids,
            points_world=points_world,
        )
        centered = points_world - centroids[label_value]
        si_coords = centered @ superior_axis
        ap_coords = centered @ anterior_axis
        lr_axis = normalize(np.cross(superior_axis, anterior_axis))
        lr_coords = centered @ lr_axis

        if np.linalg.norm(superior_axis) < 1e-6 or np.linalg.norm(anterior_axis) < 1e-6:
            continue

        seed_mask = select_seed_component(
            mask=mask,
            ijk=ijk,
            lr_coords=lr_coords,
            ap_coords=ap_coords,
            affine=canonical_img.affine,
            centroid_world=centroids[label_value],
            anterior_axis=anterior_axis,
        )
        candidate_seed = build_seed_boundary_candidate(
            shape=canonical_seg.shape,
            full_mask=mask,
            seed_mask=seed_mask,
            ijk=ijk,
            si_coords=si_coords,
            ap_coords=ap_coords,
            si_bin_size_mm=si_bin_size_mm,
            gaussian_sigma=gaussian_sigma,
        )
        candidate_adaptive = build_adaptive_candidate(
            shape=canonical_seg.shape,
            full_mask=mask,
            ijk=ijk,
            si_coords=si_coords,
            ap_coords=ap_coords,
            min_anterior_fraction=min_anterior_fraction,
            min_posterior_fraction=min_posterior_fraction,
            gaussian_sigma=gaussian_sigma,
            si_bin_size_mm=si_bin_size_mm,
            fallback_anterior_percentile=fallback_anterior_percentile,
        )

        seed_score = candidate_score(candidate_seed, mask, seed_mask, ap_coords, ijk)
        adaptive_score = candidate_score(candidate_adaptive, mask, seed_mask, ap_coords, ijk)
        seed_voxels = int(np.count_nonzero(candidate_seed))
        adaptive_voxels = int(np.count_nonzero(candidate_adaptive))
        use_seed_candidate = (
            seed_score >= adaptive_score
            and (
                adaptive_voxels == 0
                or seed_voxels >= 0.90 * adaptive_voxels
            )
        )
        body_mask = candidate_seed if use_seed_candidate else candidate_adaptive
        canonical_out[body_mask] = label_value

    retained = int(np.count_nonzero(canonical_out))
    original = int(np.count_nonzero(canonical_seg))
    retained_ratio = retained / original if original else 0.0

    canonical_ornt = io_orientation(canonical_img.affine)
    original_ornt = io_orientation(seg_img.affine)
    back_transform = ornt_transform(canonical_ornt, original_ornt)
    output_data = apply_orientation(canonical_out, back_transform)
    output_data = np.asarray(output_data, dtype=canonical_seg.dtype)
    return output_data, retained_ratio


def run_totalsegmentator_body(
    ct_path: Path,
    output_dir: Path,
    ts_cmd: str,
    license_number: str | None,
    totalseg_home_dir: Path,
) -> Path:
    command = [
        ts_cmd,
        "-i",
        str(ct_path),
        "-o",
        str(output_dir),
        "-ta",
        "vertebrae_body",
        "-q",
    ]
    if license_number:
        command.extend(["-l", license_number])

    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "TOTALSEG_HOME_DIR": str(totalseg_home_dir),
        },
    )
    if completed.returncode != 0:
        stderr = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(stderr or f"TotalSegmentator failed with exit code {completed.returncode}.")

    body_mask_path = output_dir / "vertebrae_body.nii.gz"
    if not body_mask_path.exists():
        raise FileNotFoundError(f"TotalSegmentator did not create {body_mask_path}")
    return body_mask_path


def derive_body_only_from_totalseg(
    seg_img: nib.Nifti1Image,
    body_mask_img: nib.Nifti1Image,
    max_fill_distance_mm: float,
) -> tuple[np.ndarray, float, float]:
    seg = np.asanyarray(seg_img.dataobj)
    body_mask = np.asanyarray(body_mask_img.dataobj) > 0
    if seg.shape != body_mask.shape:
        raise ValueError(
            f"Segmentation/body-mask shape mismatch: {seg.shape} vs {body_mask.shape}"
        )

    zooms = seg_img.header.get_zooms()[:3]
    distance_to_seg = ndi.distance_transform_edt(seg == 0, sampling=zooms)
    supported_body = body_mask & (distance_to_seg <= max_fill_distance_mm)
    if not np.any(supported_body):
        raise RuntimeError("No supported body region overlaps the existing segmentation.")

    direct_labels = np.where(supported_body, seg, 0)
    body_voxels = int(np.count_nonzero(supported_body))
    direct_voxels = int(np.count_nonzero(direct_labels))
    direct_coverage = direct_voxels / body_voxels if body_voxels else 0.0

    output = direct_labels.astype(seg.dtype, copy=True)
    missing = supported_body & (output == 0)
    if np.any(missing) and direct_voxels > 0:
        distances, nearest_indices = ndi.distance_transform_edt(
            output == 0,
            sampling=zooms,
            return_indices=True,
        )
        fillable = missing & (distances <= max_fill_distance_mm)
        output[fillable] = output[tuple(nearest_indices[:, fillable])]

    retained_ratio = np.count_nonzero(output) / np.count_nonzero(seg) if np.count_nonzero(seg) else 0.0
    return output, retained_ratio, direct_coverage


def save_like_reference(data: np.ndarray, reference_img: nib.Nifti1Image, output_path: Path) -> None:
    header = reference_img.header.copy()
    header.set_data_shape(data.shape)
    header.set_data_dtype(data.dtype)
    nib.save(nib.Nifti1Image(data, reference_img.affine, header), str(output_path))


def compute_subject_qa_metrics(
    original_seg: np.ndarray,
    output_seg: np.ndarray,
    min_label_retained_ratio: float,
) -> dict[str, object]:
    input_labels = [int(label) for label in np.unique(original_seg) if label > 0]
    output_labels = [int(label) for label in np.unique(output_seg) if label > 0]
    output_label_set = set(output_labels)

    dropped_labels: list[int] = []
    low_retained_labels: list[str] = []
    label_ratios: list[float] = []
    for label_value in input_labels:
        original_voxels = int(np.count_nonzero(original_seg == label_value))
        output_voxels = int(np.count_nonzero(output_seg == label_value))
        ratio = output_voxels / original_voxels if original_voxels else 0.0
        label_ratios.append(ratio)
        if label_value not in output_label_set:
            dropped_labels.append(label_value)
        elif ratio < min_label_retained_ratio:
            low_retained_labels.append(f"{label_value}:{ratio:.3f}")

    qa_status = "ok"
    if dropped_labels or low_retained_labels:
        qa_status = "warning"

    return {
        "original_voxels": int(np.count_nonzero(original_seg)),
        "output_voxels": int(np.count_nonzero(output_seg)),
        "input_label_count": len(input_labels),
        "output_label_count": len(output_labels),
        "dropped_labels": ",".join(str(label) for label in dropped_labels),
        "low_retained_labels": ",".join(low_retained_labels),
        "min_label_retained_ratio": None if not label_ratios else round(float(np.min(label_ratios)), 4),
        "median_label_retained_ratio": None if not label_ratios else round(float(np.median(label_ratios)), 4),
        "max_label_retained_ratio": None if not label_ratios else round(float(np.max(label_ratios)), 4),
        "qa_status": qa_status,
    }


def process_subject(job: SubjectJob, args: Any) -> SubjectResult:
    started = time.perf_counter()
    try:
        if job.output_seg_path.exists() and not getattr(args, "overwrite", False):
            return SubjectResult(
                subject_id=job.subject_id,
                status="skipped",
                source_seg=str(job.seg_path),
                output_seg=str(job.output_seg_path),
                elapsed_seconds=round(time.perf_counter() - started, 3),
                retained_voxel_ratio=None,
                direct_body_coverage=None,
                cleanup_removed_voxels=None,
                message="Output segmentation already exists. Use --overwrite to regenerate.",
            )

        prepare_output_target(job, overwrite=getattr(args, "overwrite", False))
        if getattr(args, "copy_ct", False) and job.output_mode == "mirrored_dataset" and job.ct_path and job.output_ct_path:
            shutil.copy2(job.ct_path, job.output_ct_path)

        if getattr(args, "dry_run", False):
            return SubjectResult(
                subject_id=job.subject_id,
                status="dry_run",
                source_seg=str(job.seg_path),
                output_seg=str(job.output_seg_path),
                elapsed_seconds=round(time.perf_counter() - started, 3),
                retained_voxel_ratio=None,
                direct_body_coverage=None,
                cleanup_removed_voxels=None,
                message="Dry run only. No segmentation generated.",
            )

        seg_img = nib.load(str(job.seg_path))
        original_seg = np.asanyarray(seg_img.dataobj)
        spacing_mm = tuple(float(zoom) for zoom in seg_img.header.get_zooms()[:3])
        direct_coverage = None
        if args.method == "cleanup_only":
            body_only_seg = original_seg.copy()
            retained_ratio = 1.0
        elif args.method == "totalseg_guided":
            if job.ct_path is None:
                raise RuntimeError("CT volume is required for --method totalseg_guided.")
            ts_output_dir = job.output_dir / "_ts_body_raw"
            ts_output_dir.mkdir(parents=True, exist_ok=True)
            body_mask_path = run_totalsegmentator_body(
                ct_path=job.ct_path,
                output_dir=ts_output_dir,
                ts_cmd=args.totalsegmentator_cmd,
                license_number=args.license_number,
                totalseg_home_dir=args.totalseg_home_dir,
            )
            body_mask_img = nib.load(str(body_mask_path))
            body_only_seg, retained_ratio, direct_coverage = derive_body_only_from_totalseg(
                seg_img=seg_img,
                body_mask_img=body_mask_img,
                max_fill_distance_mm=args.max_fill_distance_mm,
            )
            shutil.rmtree(ts_output_dir, ignore_errors=True)
            if direct_coverage < args.min_direct_body_coverage:
                raise RuntimeError(
                    f"Direct body coverage too low: {direct_coverage:.2%} < {args.min_direct_body_coverage:.2%}"
                )
        else:
            body_only_seg, retained_ratio = derive_body_only_segmentation(
                seg_img=seg_img,
                min_anterior_fraction=args.min_anterior_fraction,
                min_posterior_fraction=args.min_posterior_fraction,
                gaussian_sigma=args.gaussian_sigma,
                si_bin_size_mm=args.si_bin_size_mm,
                fallback_anterior_percentile=args.fallback_anterior_percentile,
            )
        body_only_seg, cleanup_removed_voxels = cleanup_multilabel_body_segmentation(
            seg=body_only_seg,
            spacing_mm=spacing_mm,
            cleanup_mode=args.cleanup_mode,
            min_near_fragment_mm3=args.cleanup_min_near_fragment_mm3,
            min_large_fragment_ratio=args.cleanup_min_large_fragment_ratio,
            max_gap_mm=args.cleanup_max_gap_mm,
        )
        qa_metrics = compute_subject_qa_metrics(
            original_seg=original_seg,
            output_seg=body_only_seg,
            min_label_retained_ratio=args.qa_min_label_retained_ratio,
        )
        original_voxels = int(qa_metrics["original_voxels"])
        retained_ratio = int(qa_metrics["output_voxels"]) / original_voxels if original_voxels else 0.0
        if retained_ratio < args.min_retained_ratio:
            raise RuntimeError(
                f"Retained voxel ratio too low: {retained_ratio:.2%} < {args.min_retained_ratio:.2%}"
            )

        save_like_reference(body_only_seg, seg_img, job.output_seg_path)
        message = "Body-only vertebra segmentation generated from the labeled vertebra mask."
        if args.method == "cleanup_only":
            message = "Segmentation cleanup completed on the existing labeled vertebra mask."
        elif args.method == "totalseg_guided":
            message = (
                "Body-only vertebra segmentation generated using TotalSegmentator body guidance "
                f"and original vertebra IDs. Direct coverage: {direct_coverage:.2%}."
            )
        if args.cleanup_mode != "off":
            message += f" Cleanup removed {cleanup_removed_voxels} stray voxels."
        if qa_metrics["qa_status"] != "ok":
            message += " QA warning: check dropped_labels and low_retained_labels."
        return SubjectResult(
            subject_id=job.subject_id,
            status="success",
            source_seg=str(job.seg_path),
            output_seg=str(job.output_seg_path),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            retained_voxel_ratio=round(retained_ratio, 4),
            direct_body_coverage=None if direct_coverage is None else round(direct_coverage, 4),
            cleanup_removed_voxels=cleanup_removed_voxels,
            message=message,
            **qa_metrics,
        )
    except Exception as exc:
        return SubjectResult(
            subject_id=job.subject_id,
            status="error",
            source_seg=str(job.seg_path),
            output_seg=str(job.output_seg_path),
            elapsed_seconds=round(time.perf_counter() - started, 3),
            retained_voxel_ratio=None,
            direct_body_coverage=None,
            cleanup_removed_voxels=None,
            message=str(exc),
        )


def process_jobs(jobs: list[SubjectJob], args: Any) -> list[SubjectResult]:
    num_workers = min(max(1, int(args.num_workers)), len(jobs))
    if num_workers <= 1:
        results: list[SubjectResult] = []
        progress = tqdm(
            jobs,
            desc=f"{args.method}: segmentation processing",
            unit="subject",
            dynamic_ncols=True,
        )
        for job in progress:
            result = process_subject(job, args)
            results.append(result)
            progress.set_postfix_str(f"{job.subject_id} -> {result.status}")
        return results

    indexed_results: list[SubjectResult | None] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(process_subject, job, args): (index, job)
            for index, job in enumerate(jobs)
        }
        progress = tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"{args.method}: segmentation processing ({num_workers} workers)",
            unit="subject",
            dynamic_ncols=True,
        )
        for future in progress:
            index, job = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = SubjectResult(
                    subject_id=job.subject_id,
                    status="error",
                    source_seg=str(job.seg_path),
                    output_seg=str(job.output_seg_path),
                    elapsed_seconds=0.0,
                    retained_voxel_ratio=None,
                    direct_body_coverage=None,
                    cleanup_removed_voxels=None,
                    message=str(exc),
                )
            indexed_results[index] = result
            progress.set_postfix_str(f"{job.subject_id} -> {result.status}")

    return [result for result in indexed_results if result is not None]
