from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class RHLVConfig:
    si_axis: int = 0
    ap_axis: int = 1
    lr_axis: int = 2
    lr_divisor: int = 5
    min_fake_height: float = 3.0
    height_threshold_fraction: float = 0.35
    legacy_height_threshold: float = 0.7
    clip_negative_loss: bool = True
    optimized_core_threshold: float = 0.65
    optimized_block_width: float = 0.16


def _move_to_siaplr(mask: np.ndarray, cfg: RHLVConfig) -> np.ndarray:
    return np.moveaxis(np.asarray(mask) > 0, (cfg.si_axis, cfg.ap_axis, cfg.lr_axis), (0, 1, 2))


def _bbox(mask: np.ndarray) -> tuple[slice, slice, slice] | None:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    return tuple(slice(int(lo), int(hi)) for lo, hi in zip(mins, maxs))


def _center_lr_crop(real: np.ndarray, fake: np.ndarray, cfg: RHLVConfig) -> tuple[np.ndarray, np.ndarray]:
    box = _bbox(fake)
    if box is None:
        return real[:, :, :0], fake[:, :, :0]
    si, ap, lr = box
    length = max(1, lr.stop - lr.start)
    width = max(1, int(round(length / max(cfg.lr_divisor, 1))))
    center = int(round((lr.start + lr.stop - 1) / 2))
    start = max(0, center - width // 2)
    stop = min(real.shape[2], start + width)
    start = max(0, stop - width)
    return real[si, ap, start:stop], fake[si, ap, start:stop]


def _height_profile(mask: np.ndarray) -> np.ndarray:
    _, ap, lr = mask.shape
    out = np.full((ap, lr), np.nan, dtype=float)
    for a in range(ap):
        for l in range(lr):
            si = np.flatnonzero(mask[:, a, l])
            if si.size:
                out[a, l] = float(si.max() - si.min() + 1)
    return out


def _region_values(profile: np.ndarray) -> dict[str, np.ndarray]:
    ap = profile.shape[0]
    edges = np.linspace(0, ap, 4).astype(int)
    return {
        "anterior": profile[edges[0] : edges[1], :],
        "middle": profile[edges[1] : edges[2], :],
        "posterior": profile[edges[2] : edges[3], :],
        "all": profile,
    }


def _finite_mean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else np.nan


def _finite_min(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.nanmin(arr)) if np.isfinite(arr).any() else np.nan


def _finite_max(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.nanmax(arr)) if np.isfinite(arr).any() else np.nan


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if np.isfinite(num) and np.isfinite(den) and abs(den) > 1e-8 else np.nan


def measure_real_shape(real_mask: np.ndarray, cfg: RHLVConfig | None = None) -> dict[str, float]:
    cfg = cfg or RHLVConfig()
    real = _move_to_siaplr(real_mask, cfg)
    box = _bbox(real)
    if box is None:
        return {"real_volume": 0.0, "real_height_all": np.nan, "real_height_min": np.nan, "real_height_max": np.nan}

    crop = real[box]
    profile = _height_profile(crop)
    regions = _region_values(profile)
    out: dict[str, float] = {
        "real_volume": float(real.sum()),
        "real_bbox_si": float(box[0].stop - box[0].start),
        "real_bbox_ap": float(box[1].stop - box[1].start),
        "real_bbox_lr": float(box[2].stop - box[2].start),
    }
    for name, values in regions.items():
        out[f"real_height_{name}"] = _finite_mean(values)
    out["real_height_min"] = _finite_min(profile)
    out["real_height_max"] = _finite_max(profile)
    out["real_height_ratio_min_max"] = _safe_ratio(out["real_height_min"], out["real_height_max"])
    out["real_height_anterior_posterior_ratio"] = _safe_ratio(out["real_height_anterior"], out["real_height_posterior"])
    end_mean = _finite_mean(np.asarray([out["real_height_anterior"], out["real_height_posterior"]], dtype=float))
    out["real_height_middle_end_ratio"] = _safe_ratio(out["real_height_middle"], float(end_mean))
    return out


def _rhlv_from_heights(real_height: float, fake_height: float, cfg: RHLVConfig) -> float:
    if not np.isfinite(real_height) or not np.isfinite(fake_height) or fake_height <= 1e-8:
        return np.nan
    value = (fake_height - real_height) / fake_height
    return float(np.clip(value, 0.0, 1.0)) if cfg.clip_negative_loss else float(value)


def _central_rhlv(real: np.ndarray, fake: np.ndarray, cfg: RHLVConfig) -> dict[str, float]:
    real_crop, fake_crop = _center_lr_crop(real, fake, cfg)
    if real_crop.shape[2] == 0:
        return {
            "central_real_height_all": np.nan,
            "central_fake_height_all": np.nan,
            "central_rhlv_all": np.nan,
            "central_real_height_anterior": np.nan,
            "central_fake_height_anterior": np.nan,
            "central_rhlv_anterior": np.nan,
            "central_real_height_middle": np.nan,
            "central_fake_height_middle": np.nan,
            "central_rhlv_middle": np.nan,
            "central_real_height_posterior": np.nan,
            "central_fake_height_posterior": np.nan,
            "central_rhlv_posterior": np.nan,
            "central_rhlv_max": np.nan,
            "central_height_loss_pct_max": np.nan,
            "central_wedge_index": np.nan,
            "central_biconcavity_index": np.nan,
        }
    hr = _height_profile(real_crop)
    hf = _height_profile(fake_crop)
    regions_r = _region_values(hr)
    regions_f = _region_values(hf)
    out: dict[str, float] = {}
    losses = []
    for name in ("all", "anterior", "middle", "posterior"):
        real_h = _finite_mean(regions_r[name])
        fake_h = _finite_mean(regions_f[name])
        loss = _rhlv_from_heights(real_h, fake_h, cfg)
        out[f"central_real_height_{name}"] = real_h
        out[f"central_fake_height_{name}"] = fake_h
        out[f"central_rhlv_{name}"] = loss
        if np.isfinite(loss):
            losses.append(loss)
    out["central_rhlv_max"] = float(np.nanmax(losses)) if losses else np.nan
    out["central_height_loss_pct_max"] = out["central_rhlv_max"] * 100.0 if np.isfinite(out["central_rhlv_max"]) else np.nan
    out["central_wedge_index"] = out.get("central_rhlv_anterior", np.nan) - out.get("central_rhlv_posterior", np.nan)
    central_end_mean = _finite_mean(
        np.asarray([out.get("central_rhlv_anterior", np.nan), out.get("central_rhlv_posterior", np.nan)], dtype=float)
    )
    out["central_biconcavity_index"] = out.get("central_rhlv_middle", np.nan) - central_end_mean
    return out


def _focal_rhlv(real: np.ndarray, fake: np.ndarray, cfg: RHLVConfig) -> dict[str, float]:
    hr = _height_profile(real)
    hf = _height_profile(fake)
    max_fake = _finite_max(hf)
    min_allowed = max(cfg.min_fake_height, cfg.height_threshold_fraction * max_fake if np.isfinite(max_fake) else cfg.min_fake_height)
    valid = np.isfinite(hr) & np.isfinite(hf) & (hf >= min_allowed)
    if not valid.any():
        return {
            "focal_rhlv_max": np.nan,
            "focal_rhlv_p95": np.nan,
            "focal_rhlv_top_mean": np.nan,
            "focal_area_frac_20": np.nan,
            "focal_area_frac_25": np.nan,
            "focal_area_frac_40": np.nan,
        }
    loss = (hf[valid] - hr[valid]) / np.maximum(hf[valid], 1e-8)
    if cfg.clip_negative_loss:
        loss = np.clip(loss, 0.0, 1.0)
    top_n = max(1, int(np.ceil(0.10 * len(loss))))
    top_values = np.sort(loss)[-top_n:]
    return {
        "focal_rhlv_max": float(np.nanmax(loss)),
        "focal_rhlv_p95": float(np.nanpercentile(loss, 95)),
        "focal_rhlv_top_mean": float(np.nanmean(top_values)),
        "focal_area_frac_20": float(np.mean(loss >= 0.20)),
        "focal_area_frac_25": float(np.mean(loss >= 0.25)),
        "focal_area_frac_40": float(np.mean(loss >= 0.40)),
        "focal_support_columns": int(valid.sum()),
    }


def _legacy_heights_union_bbox(fake: np.ndarray, real: np.ndarray, height_threshold: float):
    all_fake, all_real = [], []
    pre_fake, pre_real = [], []
    mid_fake, mid_real = [], []
    post_fake, post_real = [], []
    focal_losses = []

    for lr in range(real.shape[2]):
        real_slice = real[:, :, lr]
        fake_slice = fake[:, :, lr]
        if not real_slice.any() or not fake_slice.any():
            continue

        real_h = np.count_nonzero(real_slice, axis=0).astype(np.float32)
        fake_h = np.count_nonzero(fake_slice, axis=0).astype(np.float32)

        # 1. 60% Core Cutoff on the pseudo-healthy template
        fake_peak = float(fake_h.max())
        if fake_peak <= 1e-8:
            continue
        valid_cols = np.where(fake_h >= 0.60 * fake_peak)[0]
        if valid_cols.size == 0:
            continue

        ap_min, ap_max = int(valid_cols.min()), int(valid_cols.max())
        plateau_width = ap_max - ap_min + 1

        # Partition into contiguous thirds covering the whole core plateau (100% coverage, no gaps)
        w_third = plateau_width // 3
        w_remainder = plateau_width % 3

        pre_start = ap_min
        pre_end = pre_start + w_third

        mid_start = pre_end
        mid_end = mid_start + w_third + (1 if w_remainder > 0 else 0)

        post_start = mid_end
        post_end = ap_max + 1

        # Ensure indices don't overflow the slice width
        pre_start, pre_end = max(0, pre_start), min(fake_h.shape[0], pre_end)
        mid_start, mid_end = max(0, mid_start), min(fake_h.shape[0], mid_end)
        post_start, post_end = max(0, post_start), min(fake_h.shape[0], post_end)

        # Middle column center for threshold calculation
        center_col = ap_min + plateau_width // 2
        fake_threshold = float(fake_h[center_col]) * height_threshold
        real_threshold = float(real_h[center_col]) * height_threshold

        all_fake.extend(fake_h[ap_min : ap_max + 1][fake_h[ap_min : ap_max + 1] > fake_threshold])
        all_real.extend(real_h[ap_min : ap_max + 1][real_h[ap_min : ap_max + 1] > real_threshold])

        pre_fake.extend(fake_h[pre_start:pre_end][fake_h[pre_start:pre_end] > fake_threshold])
        pre_real.extend(real_h[pre_start:pre_end][real_h[pre_start:pre_end] > real_threshold])

        mid_fake.extend(fake_h[mid_start:mid_end][fake_h[mid_start:mid_end] > fake_threshold])
        mid_real.extend(real_h[mid_start:mid_end][real_h[mid_start:mid_end] > real_threshold])

        post_fake.extend(fake_h[post_start:post_end][fake_h[post_start:post_end] > fake_threshold])
        post_real.extend(real_h[post_start:post_end][real_h[post_start:post_end] > real_threshold])

        # Local column height loss over the whole core plateau
        for col in range(ap_min, ap_max + 1):
            fv = float(fake_h[col])
            rv = float(real_h[col])
            if fv > 1e-6:
                loss = (fv - rv) / fv
                focal_losses.append(loss)

    return (
        np.asarray(all_fake, dtype=np.float32),
        np.asarray(all_real, dtype=np.float32),
        np.asarray(pre_fake, dtype=np.float32),
        np.asarray(pre_real, dtype=np.float32),
        np.asarray(mid_fake, dtype=np.float32),
        np.asarray(mid_real, dtype=np.float32),
        np.asarray(post_fake, dtype=np.float32),
        np.asarray(post_real, dtype=np.float32),
        focal_losses,
    )

def _legacy_mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else 0.0


def _legacy_loss(real_height: float, fake_height: float) -> float:
    return float((fake_height - real_height) / (fake_height + 1e-6))


def _legacy_rhlv(real: np.ndarray, fake: np.ndarray, cfg: RHLVConfig) -> dict[str, float]:
    loc = np.where(fake > 0)[2]
    if loc.size == 0:
        return {
            "legacy_all_rhlv": np.nan,
            "legacy_pre_rhlv": np.nan,
            "legacy_mid_rhlv": np.nan,
            "legacy_post_rhlv": np.nan,
            "legacy_focal_rhlv": np.nan,
            "legacy_rel_height_label": np.nan,
        }

    lr_min = int(np.min(loc))
    lr_max = int(np.max(loc))
    lr_center = int(np.mean(loc))
    half_width = max(1, (lr_max - lr_min) // max(int(cfg.lr_divisor), 1))
    lr0 = max(lr_center - half_width, 0)
    lr1 = min(lr_center + half_width, real.shape[2] - 1)

    all_f, all_r, pre_f, pre_r, mid_f, mid_r, post_f, post_r, focal_losses = _legacy_heights_union_bbox(
        fake[:, :, lr0 : lr1 + 1],
        real[:, :, lr0 : lr1 + 1],
        float(cfg.legacy_height_threshold),
    )

    all_fake = _legacy_mean(all_f)
    all_real = _legacy_mean(all_r)
    pre_fake = _legacy_mean(pre_f)
    pre_real = _legacy_mean(pre_r)
    mid_fake = _legacy_mean(mid_f)
    mid_real = _legacy_mean(mid_r)
    post_fake = _legacy_mean(post_f)
    post_real = _legacy_mean(post_r)

    min_real = min(pre_real, mid_real, post_real)
    max_real = max(pre_real, mid_real, post_real)

    if cfg.clip_negative_loss:
        focal_losses = [float(np.clip(l, 0.0, 1.0)) for l in focal_losses]
    legacy_focal = float(np.max(focal_losses)) if focal_losses else 0.0

    return {
        "legacy_all_rhlv": _legacy_loss(all_real, all_fake),
        "legacy_pre_rhlv": _legacy_loss(pre_real, pre_fake),
        "legacy_mid_rhlv": _legacy_loss(mid_real, mid_fake),
        "legacy_post_rhlv": _legacy_loss(post_real, post_fake),
        "legacy_focal_rhlv": legacy_focal,
        "legacy_rel_height_label": float(min_real / (max_real + 1e-6)),
    }


def _original_legacy_rhlv_with_opts(
    real: np.ndarray,
    fake: np.ndarray,
    cfg: RHLVConfig,
    apply_scaling: bool,
    prefix: str,
    *,
    report_support: bool = False,
) -> dict[str, float]:
    # Find the non-zero slices along Axis 2 (the left-right or lateral axis) of the fake mask
    loc = np.where(fake > 0)[2]
    if loc.size == 0:
        out = {
            f"{prefix}_pre_rhlv": np.nan,
            f"{prefix}_mid_rhlv": np.nan,
            f"{prefix}_post_rhlv": np.nan,
        }
        if report_support:
            for region in ("anterior", "middle", "posterior"):
                for mask in ("observed", "reference"):
                    out[f"{mask}_{region}_height"] = np.nan
                    out[f"{mask}_{region}_columns"] = 0
        return out

    min_z = int(np.min(loc))
    max_z = int(np.max(loc))
    center_z = int(np.mean(loc))
    length = max(1, (max_z - min_z) // max(int(cfg.lr_divisor), 1))

    z_start = max(0, center_z - length)
    z_end = min(real.shape[2], center_z + length)

    seg_real_filtered = real[:, :, z_start:z_end]
    seg_fake_filtered = fake[:, :, z_start:z_end]

    all_heights_fake = []
    all_heights_label = []
    pre_heights_fake = []
    pre_heights_label = []
    mid_heights_fake = []
    mid_heights_label = []
    post_heights_fake = []
    post_heights_label = []

    for z in range(seg_real_filtered.shape[2]):
        slice_real = seg_real_filtered[:, :, z]
        slice_fake = seg_fake_filtered[:, :, z]

        if np.any(slice_real) and np.any(slice_fake):
            loc_fake = np.where(slice_fake)[1]
            if loc_fake.size == 0:
                continue
            y_min = int(np.min(loc_fake))
            y_max = int(np.max(loc_fake))
            y_range = y_max - y_min
            one_third_y = int(y_min + y_range / 3)
            two_third_y = int(y_min + 2 * y_range / 3)

            all_height_fake = np.count_nonzero(slice_fake, axis=0).astype(np.float32)
            center_height_fake = float(all_height_fake[int(np.mean(loc_fake))])

            pre_height_fake = all_height_fake[y_min:one_third_y]
            mid_height_fake = all_height_fake[one_third_y:two_third_y]
            post_height_fake = all_height_fake[two_third_y:y_max + 1]

            loc_real = np.where(slice_real)[1]
            if loc_real.size == 0:
                continue
            all_height_label = np.count_nonzero(slice_real, axis=0).astype(np.float32)
            center_height_label = float(all_height_label[int(np.mean(loc_real))])

            pre_height_label = all_height_label[y_min:one_third_y]
            mid_height_label = all_height_label[one_third_y:two_third_y]
            post_height_label = all_height_label[two_third_y:y_max + 1]

            if apply_scaling:
                all_scale_ratio = 1.0
                pre_scale_ratio = 1.0
                mid_scale_ratio = 1.0
                post_scale_ratio = 1.0

                if all_height_label.size > 0 and all_height_fake.size > 0:
                    if all_height_label.max() > all_height_fake.max():
                        all_scale_ratio = float(all_height_label.max() / (all_height_fake.max() + 1e-6))
                if pre_height_label.size > 0 and pre_height_fake.size > 0:
                    if pre_height_label.max() > pre_height_fake.max():
                        pre_scale_ratio = float(pre_height_label.max() / (pre_height_fake.max() + 1e-6))
                if mid_height_label.size > 0 and mid_height_fake.size > 0:
                    if mid_height_label.max() > mid_height_fake.max():
                        mid_scale_ratio = float(mid_height_label.max() / (mid_height_fake.max() + 1e-6))
                if post_height_label.size > 0 and post_height_fake.size > 0:
                    if post_height_label.max() > post_height_fake.max():
                        post_scale_ratio = float(post_height_label.max() / (post_height_fake.max() + 1e-6))

                all_height_fake = all_height_fake * all_scale_ratio
                center_height_fake = center_height_fake * all_scale_ratio
                pre_height_fake = pre_height_fake * pre_scale_ratio
                mid_height_fake = mid_height_fake * mid_scale_ratio
                post_height_fake = post_height_fake * post_scale_ratio

            height_threshold = float(cfg.legacy_height_threshold)

            all_heights_fake.extend(all_height_fake[all_height_fake > (center_height_fake * height_threshold)])
            all_heights_label.extend(all_height_label[all_height_label > (center_height_label * height_threshold)])
            pre_heights_fake.extend(pre_height_fake[pre_height_fake > (center_height_fake * height_threshold)])
            pre_heights_label.extend(pre_height_label[pre_height_label > (center_height_label * height_threshold)])
            mid_heights_fake.extend(mid_height_fake[mid_height_fake > (center_height_fake * height_threshold)])
            mid_heights_label.extend(mid_height_label[mid_height_label > (center_height_label * height_threshold)])
            post_heights_fake.extend(post_height_fake[post_height_fake > (center_height_fake * height_threshold)])
            post_heights_label.extend(post_height_label[post_height_label > (center_height_label * height_threshold)])

    pre_fake_arr = np.array(pre_heights_fake)
    pre_real_arr = np.array(pre_heights_label)
    mid_fake_arr = np.array(mid_heights_fake)
    mid_real_arr = np.array(mid_heights_label)
    post_fake_arr = np.array(post_heights_fake)
    post_real_arr = np.array(post_heights_label)

    pre_fake = float(np.mean(pre_fake_arr)) if pre_fake_arr.size > 0 else 0.0
    pre_real = float(np.mean(pre_real_arr)) if pre_real_arr.size > 0 else 0.0
    mid_fake = float(np.mean(mid_fake_arr)) if mid_fake_arr.size > 0 else 0.0
    mid_real = float(np.mean(mid_real_arr)) if mid_real_arr.size > 0 else 0.0
    post_fake = float(np.mean(post_fake_arr)) if post_fake_arr.size > 0 else 0.0
    post_real = float(np.mean(post_real_arr)) if post_real_arr.size > 0 else 0.0

    out = {
        f"{prefix}_pre_rhlv": _legacy_loss(pre_real, pre_fake),
        f"{prefix}_mid_rhlv": _legacy_loss(mid_real, mid_fake),
        f"{prefix}_post_rhlv": _legacy_loss(post_real, post_fake),
    }
    if report_support:
        for region, obs, ref, obs_cols, ref_cols in (
            ("anterior", pre_real, pre_fake, pre_real_arr.size, pre_fake_arr.size),
            ("middle", mid_real, mid_fake, mid_real_arr.size, mid_fake_arr.size),
            ("posterior", post_real, post_fake, post_real_arr.size, post_fake_arr.size),
        ):
            out.update({
                f"observed_{region}_height": obs,
                f"reference_{region}_height": ref,
                f"observed_{region}_columns": int(obs_cols),
                f"reference_{region}_columns": int(ref_cols),
            })
    return out


def _original_legacy_rhlv(real: np.ndarray, fake: np.ndarray, cfg: RHLVConfig) -> dict[str, float]:
    import warnings
    warnings.warn(
        "Feature family 'original_healthivert_rhlv_svm' uses the legacy original "
        "slicing, one-sided peak scaling, and column-third logic from the source method.",
        UserWarning
    )
    return _original_legacy_rhlv_with_opts(real, fake, cfg, apply_scaling=True, prefix="original")


def _original_noscale_rhlv(real: np.ndarray, fake: np.ndarray, cfg: RHLVConfig) -> dict[str, float]:
    return _original_legacy_rhlv_with_opts(real, fake, cfg, apply_scaling=False, prefix="original_healthivert_noscale")


def _compute_robust_ap_lr_heightmap_rhlv(real: np.ndarray, fake: np.ndarray) -> dict[str, float]:
    """
    Computes robust AP-overlapping sagittal and Left-Right stratified height-loss
    as well as connected-component QC features.
    """
    from scipy import ndimage

    # QC 3D Connected Component Count on raw fake mask
    labeled_3d, count_3d = ndimage.label(fake > 0)
    fake_component_count = float(count_3d)
    if count_3d > 0:
        comp_sizes = np.bincount(labeled_3d.ravel())
        largest_comp_size = comp_sizes[1:].max() if len(comp_sizes) > 1 else 0
        fake_largest_component_fraction = float(largest_comp_size) / float(fake.sum() + 1e-8)
    else:
        fake_largest_component_fraction = 0.0

    # Stable fake target is the largest component
    if count_3d > 1:
        comp_sizes = np.bincount(labeled_3d.ravel())
        largest_idx = comp_sizes[1:].argmax() + 1
        fake_stable = (labeled_3d == largest_idx)
    else:
        fake_stable = fake.copy()

    H_real = np.sum(real, axis=0)  # [AP, LR]
    H_fake = np.sum(fake_stable, axis=0)  # [AP, LR]

    features = {
        "rhlv_ant_mean": 0.0, "rhlv_mid_mean": 0.0, "rhlv_post_mean": 0.0,
        "rhlv_sag_max": 0.0, "rhlv_sag_p95": 0.0, "rhlv_sag_top20_mean": 0.0,
        "loss_A1": 0.0, "loss_A2": 0.0, "loss_M": 0.0, "loss_P1": 0.0, "loss_P2": 0.0,
        "lr_left_loss_mean": 0.0, "lr_center_loss_mean": 0.0, "lr_right_loss_mean": 0.0,
        "lr_max_loss": 0.0, "lr_asymmetry_index": 0.0,
        "negative_loss_fraction": 0.0, "fake_component_count": fake_component_count,
        "fake_largest_component_fraction": fake_largest_component_fraction, "fake_edge_slope_score": 0.0,
        "real_greater_than_fake_fraction": 0.0, "fake_core_width": 0.0,
        "n_valid_columns": 0.0
    }

    if H_real.sum() == 0 or H_fake.sum() == 0:
        return features

    fake_peak = np.max(H_fake)
    if fake_peak <= 0:
        return features

    # Core bounding box
    rows, cols = np.where(H_fake >= 0.1 * fake_peak)
    if rows.size == 0 or cols.size == 0:
        return features
        
    ap_min, ap_max = int(rows.min()), int(rows.max())
    lr_min, lr_max = int(cols.min()), int(cols.max())
    features["fake_core_width"] = float(lr_max - lr_min + 1)

    margin_ap = max(1, int(0.1 * (ap_max - ap_min)))
    margin_lr = max(1, int(0.1 * (lr_max - lr_min)))
    
    ap_range_valid = np.arange(ap_min + margin_ap, ap_max - margin_ap + 1)
    lr_range_valid = np.arange(lr_min + margin_lr, lr_max - margin_lr + 1)

    if len(ap_range_valid) == 0 or len(lr_range_valid) == 0:
        return features

    # 2D Connected Component Filter on fake
    labeled_2d, count_2d = ndimage.label(H_fake >= 0.1 * fake_peak)
    if count_2d > 0:
        comp_sizes_2d = np.bincount(labeled_2d.ravel())
        largest_comp_idx = comp_sizes_2d[1:].argmax() + 1
        largest_component_mask = (labeled_2d == largest_comp_idx)
    else:
        largest_component_mask = np.ones_like(H_fake, dtype=bool)

    # Compute raw loss and clipped loss (real = 0 kept as 100% loss)
    raw_loss = np.zeros_like(H_fake, dtype=float)
    mask_h_fake = (H_fake > 0)
    raw_loss[mask_h_fake] = (H_fake[mask_h_fake] - H_real[mask_h_fake]) / H_fake[mask_h_fake]
    loss = np.clip(raw_loss, 0.0, 1.0)

    # QC gradient/edge slope
    grads = np.gradient(H_fake)
    flat_grads = np.concatenate([g.ravel() for g in grads])
    features["fake_edge_slope_score"] = float(np.std(flat_grads))
    
    # real_greater_than_fake_fraction_on_overlap: computed only on the overlap where both real and fake are positive
    active = (H_fake > 0) & (H_real > 0)
    if active.sum() > 0:
        features["real_greater_than_fake_fraction"] = float((H_real[active] > H_fake[active]).sum()) / float(active.sum())

    # Normalized row/col mappings
    ap_width_den = float(ap_max - ap_min) if ap_max > ap_min else 1.0
    lr_width_den = float(lr_max - lr_min) if lr_max > lr_min else 1.0

    # Segments setup
    rows_A1 = [r for r in ap_range_valid if ((r - ap_min) / ap_width_den) <= 0.3]
    rows_A2 = [r for r in ap_range_valid if 0.15 <= ((r - ap_min) / ap_width_den) <= 0.45]
    rows_M = [r for r in ap_range_valid if 0.35 <= ((r - ap_min) / ap_width_den) <= 0.65]
    rows_P1 = [r for r in ap_range_valid if 0.55 <= ((r - ap_min) / ap_width_den) <= 0.85]
    rows_P2 = [r for r in ap_range_valid if ((r - ap_min) / ap_width_den) >= 0.7]

    rows_ant = [r for r in ap_range_valid if ((r - ap_min) / ap_width_den) <= 0.33]
    rows_mid = [r for r in ap_range_valid if 0.33 < ((r - ap_min) / ap_width_den) < 0.66]
    rows_post = [r for r in ap_range_valid if ((r - ap_min) / ap_width_den) >= 0.66]

    cols_left = [c for c in lr_range_valid if ((c - lr_min) / lr_width_den) <= 0.33]
    cols_center = [c for c in lr_range_valid if 0.33 < ((c - lr_min) / lr_width_den) < 0.66]
    cols_right = [c for c in lr_range_valid if ((c - lr_min) / lr_width_den) >= 0.66]

    # Helper function for local thresholding
    def get_valid_loss_vals(rows_sub, cols_sub):
        if len(rows_sub) == 0 or len(cols_sub) == 0:
            return np.array([])
        fake_sub = H_fake[np.ix_(rows_sub, cols_sub)]
        local_peak = np.max(fake_sub) if fake_sub.size > 0 else 0.0
        if local_peak <= 0.0:
            return np.array([])
        
        vals = []
        for r in rows_sub:
            for c in cols_sub:
                if H_fake[r, c] >= 0.65 * local_peak and largest_component_mask[r, c]:
                    vals.append(loss[r, c])
        return np.array(vals)

    # 1. Sagittal window features
    loss_A1_vals = get_valid_loss_vals(rows_A1, lr_range_valid)
    loss_A2_vals = get_valid_loss_vals(rows_A2, lr_range_valid)
    loss_M_vals = get_valid_loss_vals(rows_M, lr_range_valid)
    loss_P1_vals = get_valid_loss_vals(rows_P1, lr_range_valid)
    loss_P2_vals = get_valid_loss_vals(rows_P2, lr_range_valid)

    features["loss_A1"] = float(np.mean(loss_A1_vals)) if loss_A1_vals.size > 0 else 0.0
    features["loss_A2"] = float(np.mean(loss_A2_vals)) if loss_A2_vals.size > 0 else 0.0
    features["loss_M"] = float(np.mean(loss_M_vals)) if loss_M_vals.size > 0 else 0.0
    features["loss_P1"] = float(np.mean(loss_P1_vals)) if loss_P1_vals.size > 0 else 0.0
    features["loss_P2"] = float(np.mean(loss_P2_vals)) if loss_P2_vals.size > 0 else 0.0

    loss_ant_vals = get_valid_loss_vals(rows_ant, lr_range_valid)
    loss_mid_vals = get_valid_loss_vals(rows_mid, lr_range_valid)
    loss_post_vals = get_valid_loss_vals(rows_post, lr_range_valid)

    features["rhlv_ant_mean"] = float(np.mean(loss_ant_vals)) if loss_ant_vals.size > 0 else 0.0
    features["rhlv_mid_mean"] = float(np.mean(loss_mid_vals)) if loss_mid_vals.size > 0 else 0.0
    features["rhlv_post_mean"] = float(np.mean(loss_post_vals)) if loss_post_vals.size > 0 else 0.0

    # Global core statistics
    valid_all_vals = get_valid_loss_vals(ap_range_valid, lr_range_valid)
    features["n_valid_columns"] = float(len(valid_all_vals))
    if len(valid_all_vals) > 0:
        features["rhlv_sag_max"] = float(valid_all_vals.max())
        features["rhlv_sag_p95"] = float(np.percentile(valid_all_vals, 95))
        sorted_losses = np.sort(valid_all_vals)
        k = max(1, len(sorted_losses) // 5)
        features["rhlv_sag_top20_mean"] = float(np.mean(sorted_losses[-k:]))
        
        # Calculate negative_loss_fraction using raw_loss on global plateau
        raw_vals = []
        for r in ap_range_valid:
            for c in lr_range_valid:
                if H_fake[r, c] >= 0.65 * fake_peak and largest_component_mask[r, c]:
                    raw_vals.append(raw_loss[r, c])
        raw_vals = np.array(raw_vals)
        features["negative_loss_fraction"] = float((raw_vals < 0).sum()) / float(len(raw_vals)) if len(raw_vals) > 0 else 0.0

    # 2. LR-stratified features
    loss_left_vals = get_valid_loss_vals(ap_range_valid, cols_left)
    loss_center_vals = get_valid_loss_vals(ap_range_valid, cols_center)
    loss_right_vals = get_valid_loss_vals(ap_range_valid, cols_right)

    features["lr_left_loss_mean"] = float(np.mean(loss_left_vals)) if loss_left_vals.size > 0 else 0.0
    features["lr_center_loss_mean"] = float(np.mean(loss_center_vals)) if loss_center_vals.size > 0 else 0.0
    features["lr_right_loss_mean"] = float(np.mean(loss_right_vals)) if loss_right_vals.size > 0 else 0.0
    features["lr_max_loss"] = max(features["lr_left_loss_mean"], features["lr_center_loss_mean"], features["lr_right_loss_mean"])
    features["lr_asymmetry_index"] = abs(features["lr_left_loss_mean"] - features["lr_right_loss_mean"])

    return features


def _shape_metrics(real: np.ndarray, fake: np.ndarray) -> dict[str, float]:
    depth = real.shape[0]  # SI axis is moved to Axis 0
    real_profile = [float(real[z, :, :].sum()) for z in range(depth)]
    fake_profile = [float(fake[z, :, :].sum()) for z in range(depth)]
    
    real_active = [a for a in real_profile if a > 0]
    fake_active = [a for a in fake_profile if a > 0]
    
    real_height = float(len(real_active))
    fake_height = float(len(fake_active))
    height_ratio = real_height / max(1.0, fake_height)
    
    real_voxels = float(real.sum())
    fake_voxels = float(fake.sum())
    volume_ratio = real_voxels / max(1.0, fake_voxels)
    
    # Normalized profiles for DTW
    real_norm = np.array(real_active) / max(1.0, sum(real_active))
    fake_norm = np.array(fake_active) / max(1.0, sum(fake_active))
    
    dtw_dist = 0.0
    if len(real_norm) > 0 and len(fake_norm) > 0:
        N, M = len(real_norm), len(fake_norm)
        cost = np.zeros((N, M))
        cost[0, 0] = abs(real_norm[0] - fake_norm[0])
        for i in range(1, N):
            cost[i, 0] = cost[i-1, 0] + abs(real_norm[i] - fake_norm[0])
        for j in range(1, M):
            cost[0, j] = cost[0, j-1] + abs(real_norm[0] - fake_norm[j])
        for i in range(1, N):
            for j in range(1, M):
                cost[i, j] = abs(real_norm[i] - fake_norm[j]) + min(cost[i-1, j], cost[i, j-1], cost[i-1, j-1])
        dtw_dist = float(cost[-1, -1])
        
    max_real_area = float(max(real_profile)) if real_profile else 0.0
    max_fake_area = float(max(fake_profile)) if fake_profile else 0.0
    max_area_ratio = max_real_area / max(1.0, max_fake_area)
    
    return {
        "shape_volume_ratio": volume_ratio,
        "shape_height_ratio": height_ratio,
        "shape_dtw_area_dist": dtw_dist,
        "shape_max_area_ratio": max_area_ratio,
    }


def _optimized_rhlv(real: np.ndarray, fake: np.ndarray, cfg: RHLVConfig) -> dict[str, float]:
    loc = np.where(fake > 0)[2]
    if loc.size == 0:
        return {
            "optimized_pre_rhlv": np.nan,
            "optimized_mid_rhlv": np.nan,
            "optimized_post_rhlv": np.nan,
            "optimized_focal_rhlv": np.nan,
            "optimized_rhlv_max": np.nan,
            "global_height_loss": np.nan,
        }

    lr_min = int(np.min(loc))
    lr_max = int(np.max(loc))
    lr_center = int(np.mean(loc))
    half_width = max(1, (lr_max - lr_min) // max(int(cfg.lr_divisor), 1))
    lr0 = max(lr_center - half_width, 0)
    lr1 = min(lr_center + half_width, real.shape[2] - 1)

    real_crop = real[:, :, lr0 : lr1 + 1]
    fake_crop = fake[:, :, lr0 : lr1 + 1]

    pre_fake_list, pre_real_list = [], []
    mid_fake_list, mid_real_list = [], []
    post_fake_list, post_real_list = [], []
    ghl_list = []
    focal_losses = []

    core_th = float(cfg.optimized_core_threshold)

    for lr in range(real_crop.shape[2]):
        real_slice = real_crop[:, :, lr]
        fake_slice = fake_crop[:, :, lr]
        if not real_slice.any() or not fake_slice.any():
            continue

        real_h = np.count_nonzero(real_slice, axis=0).astype(np.float32)
        fake_h = np.count_nonzero(fake_slice, axis=0).astype(np.float32)

        fake_peak = float(fake_h.max())
        if fake_peak <= 1e-8:
            continue
        valid_cols = np.where(fake_h >= core_th * fake_peak)[0]
        if valid_cols.size == 0:
            continue

        ap_min, ap_max = int(valid_cols.min()), int(valid_cols.max())
        plateau_width = ap_max - ap_min + 1

        # Partition into contiguous thirds covering the whole core plateau (100% coverage, no gaps)
        w_third = plateau_width // 3
        w_remainder = plateau_width % 3

        pre_start = ap_min
        pre_end = pre_start + w_third

        mid_start = pre_end
        mid_end = mid_start + w_third + (1 if w_remainder > 0 else 0)

        post_start = mid_end
        post_end = ap_max + 1

        # Clip bounds safely
        W = fake_h.shape[0]
        pre_start, pre_end = max(0, pre_start), min(W, pre_end)
        mid_start, mid_end = max(0, mid_start), min(W, mid_end)
        post_start, post_end = max(0, post_start), min(W, post_end)

        # 1. Discrete Optimized Heights (independent blocks)
        if pre_end > pre_start:
            pre_fake_list.extend(fake_h[pre_start:pre_end])
            pre_real_list.extend(real_h[pre_start:pre_end])
        if mid_end > mid_start:
            mid_fake_list.extend(fake_h[mid_start:mid_end])
            mid_real_list.extend(real_h[mid_start:mid_end])
        if post_end > post_start:
            post_fake_list.extend(fake_h[post_start:post_end])
            post_real_list.extend(real_h[post_start:post_end])

        # 2. Continuous Global Height Loss (GHL) - Top 30% worst columns to focus on the compression zone
        col_losses = (fake_h[valid_cols] - real_h[valid_cols]) / np.maximum(fake_h[valid_cols], 1e-8)
        if cfg.clip_negative_loss:
            col_losses = np.clip(col_losses, 0.0, 1.0)
        n_top = max(1, int(np.ceil(0.30 * len(col_losses))))
        worst_losses = np.sort(col_losses)[-n_top:]
        ghl_list.append(float(np.mean(worst_losses)))

        # Local column height loss over the whole core plateau
        for col in range(ap_min, ap_max + 1):
            fv = float(fake_h[col])
            rv = float(real_h[col])
            if fv > 1e-6:
                loss = (fv - rv) / fv
                focal_losses.append(loss)

    pre_fake_val = float(np.mean(pre_fake_list)) if pre_fake_list else 0.0
    pre_real_val = float(np.mean(pre_real_list)) if pre_real_list else 0.0
    mid_fake_val = float(np.mean(mid_fake_list)) if mid_fake_list else 0.0
    mid_real_val = float(np.mean(mid_real_list)) if mid_real_list else 0.0
    post_fake_val = float(np.mean(post_fake_list)) if post_fake_list else 0.0
    post_real_val = float(np.mean(post_real_list)) if post_real_list else 0.0

    pre_loss = _legacy_loss(pre_real_val, pre_fake_val)
    mid_loss = _legacy_loss(mid_real_val, mid_fake_val)
    post_loss = _legacy_loss(post_real_val, post_fake_val)

    if cfg.clip_negative_loss:
        pre_loss = float(np.clip(pre_loss, 0.0, 1.0))
        mid_loss = float(np.clip(mid_loss, 0.0, 1.0))
        post_loss = float(np.clip(post_loss, 0.0, 1.0))
        focal_losses = [float(np.clip(l, 0.0, 1.0)) for l in focal_losses]

    opt_focal = float(np.max(focal_losses)) if focal_losses else 0.0

    opt_losses = [l for l in (pre_loss, mid_loss, post_loss, opt_focal) if np.isfinite(l)]
    opt_max = float(np.max(opt_losses)) if opt_losses else np.nan

    global_height_loss = float(np.mean(ghl_list)) if ghl_list else np.nan

    return {
        "optimized_pre_rhlv": pre_loss,
        "optimized_mid_rhlv": mid_loss,
        "optimized_post_rhlv": post_loss,
        "optimized_focal_rhlv": opt_focal,
        "optimized_rhlv_max": opt_max,
        "global_height_loss": global_height_loss,
    }


def _grid_ghl(real: np.ndarray, fake: np.ndarray, cfg: RHLVConfig) -> dict[str, float]:
    loc = np.where(fake > 0)[2]
    if loc.size == 0:
        return {
            "grid_ghl_pre": np.nan,
            "grid_ghl_mid": np.nan,
            "grid_ghl_post": np.nan,
            "grid_ghl_max": np.nan,
        }

    lr_min = int(np.min(loc))
    lr_max = int(np.max(loc))
    
    # Split LR lateral axis into 3 lateral zones (Left, Center, Right thirds)
    lr_width = lr_max - lr_min + 1
    lr_third = max(1, lr_width // 3)
    
    lr_zones = [
        (lr_min, min(lr_max + 1, lr_min + lr_third)),
        (min(lr_max + 1, lr_min + lr_third), min(lr_max + 1, lr_min + 2 * lr_third)),
        (min(lr_max + 1, lr_min + 2 * lr_third), lr_max + 1),
    ]

    ghl_pre_list = []
    ghl_mid_list = []
    ghl_post_list = []
    
    # Core AP threshold
    core_th = float(cfg.optimized_core_threshold)
    
    for z_start, z_end in lr_zones:
        if z_start >= z_end:
            continue
        # Slice crop for this lateral zone
        real_zone = real[:, :, z_start:z_end]
        fake_zone = fake[:, :, z_start:z_end]
        
        # Mean height profiles across the lateral zone slices
        real_h_list = []
        fake_h_list = []
        for lr in range(real_zone.shape[2]):
            rs = real_zone[:, :, lr]
            fs = fake_zone[:, :, lr]
            if rs.any() and fs.any():
                real_h_list.append(np.count_nonzero(rs, axis=0).astype(np.float32))
                fake_h_list.append(np.count_nonzero(fs, axis=0).astype(np.float32))
                
        if not fake_h_list:
            continue
            
        real_h = np.mean(real_h_list, axis=0)
        fake_h = np.mean(fake_h_list, axis=0)
        
        fake_peak = float(fake_h.max())
        if fake_peak <= 1e-8:
            continue
        valid_cols = np.where(fake_h >= core_th * fake_peak)[0]
        if valid_cols.size == 0:
            continue
            
        ap_min, ap_max = int(valid_cols.min()), int(valid_cols.max())
        W = ap_max - ap_min + 1
        
        # segment width: 35% of the core plateau (creates a beautiful overlap)
        seg_w = max(3, int(round(W * 0.35)))
        
        # 5 equally spaced centers across [ap_min, ap_max]
        centers = [
            int(ap_min + W * 0.10),
            int(ap_min + W * 0.30),
            int(ap_min + W * 0.50),
            int(ap_min + W * 0.70),
            int(ap_min + W * 0.90),
        ]
        
        # AP bounds for each of the 5 segments
        ap_bounds = []
        for c in centers:
            start = max(ap_min, c - seg_w // 2)
            end = min(ap_max + 1, start + seg_w)
            ap_bounds.append((start, end))
            
        # Calculate local GHL for each of the 5 segments
        for idx, (start, end) in enumerate(ap_bounds):
            if end <= start:
                continue
            diff = fake_h[start:end] - real_h[start:end]
            if cfg.clip_negative_loss:
                diff = np.clip(diff, 0.0, None)
            sum_diff = float(np.sum(diff))
            sum_fake = float(np.sum(fake_h[start:end]))
            
            if sum_fake < 1.0:
                ghl_val = 0.0
            else:
                ghl_val = sum_diff / sum_fake
                
            # Classify into pre (0, 1), mid (2), post (3, 4)
            if idx in (0, 1):
                ghl_pre_list.append(ghl_val)
            elif idx == 2:
                ghl_mid_list.append(ghl_val)
            else:
                ghl_post_list.append(ghl_val)

    pre_max = float(np.max(ghl_pre_list)) if ghl_pre_list else 0.0
    mid_max = float(np.max(ghl_mid_list)) if ghl_mid_list else 0.0
    post_max = float(np.max(ghl_post_list)) if ghl_post_list else 0.0
    
    all_max = max(pre_max, mid_max, post_max)
    
    return {
        "grid_ghl_pre": pre_max,
        "grid_ghl_mid": mid_max,
        "grid_ghl_post": post_max,
        "grid_ghl_max": all_max,
    }


def compute_mask_pair_features(
    real_mask: np.ndarray,
    fake_mask: np.ndarray | None = None,
    cfg: RHLVConfig | None = None,
) -> dict[str, float]:
    cfg = cfg or RHLVConfig()
    out = measure_real_shape(real_mask, cfg)
    real = _move_to_siaplr(real_mask, cfg)
    if fake_mask is None:
        return out
    fake = _move_to_siaplr(fake_mask, cfg)
    out.update(_legacy_rhlv(real, fake, cfg))
    out.update(_original_legacy_rhlv(real, fake, cfg))
    out.update(_original_noscale_rhlv(real, fake, cfg))
    out.update(_compute_robust_ap_lr_heightmap_rhlv(real, fake))
    out.update(_central_rhlv(real, fake, cfg))
    out.update(_focal_rhlv(real, fake, cfg))
    out.update(_shape_metrics(real, fake))
    out.update(_optimized_rhlv(real, fake, cfg))
    out.update(_grid_ghl(real, fake, cfg))
    
    vol_real = float(real.sum())
    vol_fake = float(fake.sum())
    inter = float((real & fake).sum())
    union = float((real | fake).sum())
    out["pair_real_volume"] = vol_real
    out["pair_fake_volume"] = vol_fake
    out["pair_volume_deficit_pct"] = float(np.clip(((vol_fake - vol_real) / (vol_fake + 1e-8)) * 100.0, 0.0, 100.0)) if vol_fake else np.nan
    out["pair_dice_3d"] = float((2 * inter) / (vol_real + vol_fake + 1e-8)) if (vol_real + vol_fake) else np.nan
    out["pair_iou_3d"] = float(inter / (union + 1e-8)) if union else np.nan
    return out


def select_feature_columns(df_columns: Mapping[str, object] | list[str], prefix: str) -> list[str]:
    columns = list(df_columns)
    return [col for col in columns if str(col).startswith(prefix)]


def visualize_rhlv_computation(
    real_mask: np.ndarray,
    fake_mask: np.ndarray,
    cfg: RHLVConfig | None = None,
    plot_path: str | None = None,
    show: bool = True,
    vertebra_id: str = "Vertebra_Sample",
):
    """
    Renders and saves a beautiful 3-panel clinical diagnostic dashboard
    demonstrating the exact column-wise RHLV measurements, Genant thresholds,
    and contiguous 100% full-core plateau partitioning.
    """
    import matplotlib.pyplot as plt
    cfg = cfg or RHLVConfig()
    
    # 1. Aligned profile representations
    real = _move_to_siaplr(real_mask, cfg)
    fake = _move_to_siaplr(fake_mask, cfg)
    
    # Find active slices along Left-Right axis
    loc = np.where(fake > 0)[2]
    if loc.size == 0:
        print("[WARNING] Empty fake mask, skipping visualization.")
        return
        
    lr_min = int(np.min(loc))
    lr_max = int(np.max(loc))
    lr_center = int(np.mean(loc))
    half_width = max(1, (lr_max - lr_min) // max(int(cfg.lr_divisor), 1))
    lr0 = max(lr_center - half_width, 0)
    lr1 = min(lr_center + half_width, real.shape[2] - 1)
    
    real_crop = real[:, :, lr0 : lr1 + 1]
    fake_crop = fake[:, :, lr0 : lr1 + 1]
    
    # Compute heights over the entire crop
    all_f, all_r, pre_f, pre_r, mid_f, mid_r, post_f, post_r, focal_losses = _legacy_heights_union_bbox(
        fake_crop, real_crop, float(cfg.legacy_height_threshold)
    )
    
    h_fake = np.array([_legacy_mean(pre_f), _legacy_mean(mid_f), _legacy_mean(post_f)])
    h_real = np.array([_legacy_mean(pre_r), _legacy_mean(mid_r), _legacy_mean(post_r)])
    rhlv = np.array([
        _legacy_loss(h_real[0], h_fake[0]),
        _legacy_loss(h_real[1], h_fake[1]),
        _legacy_loss(h_real[2], h_fake[2]),
    ])
    hl_pct = rhlv * 100
    
    # Style constants
    C_FAKE = '#2ecc71'       # Vibrant Green for Pseudo-healthy
    C_REAL = '#e74c3c'       # Vibrant Red for Real
    C_DIFF = '#f1c40f'       # Gold for Difference
    C_WARN = '#e67e22'       # Orange
    C_BG = '#fdfdfd'         # Clean background
    
    GENANT_T1 = 0.20
    GENANT_T2 = 0.25
    GENANT_T3 = 0.40
    
    cols = ['Anterior', 'Middle', 'Posterior']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='white')
    
    # Panel 1: Height bars
    ax1 = axes[0]
    ax1.set_facecolor(C_BG)
    x = np.arange(3)
    w = 0.32
    ax1.bar(x - w/2, h_fake, w, label='Pseudo-healthy', color=C_FAKE, alpha=0.85, edgecolor='#ccc')
    ax1.bar(x + w/2, h_real, w, label='Real (fractured)', color=C_REAL, alpha=0.85, edgecolor='#ccc')
    for i in range(3):
        pct = hl_pct[i]
        color = C_DIFF if pct < 20 else C_WARN if pct < 25 else C_REAL
        ax1.text(x[i], max(h_fake[i], h_real[i]) + 0.5, f'−{pct:.1f}%',
                 ha='center', va='bottom', fontsize=11, fontweight='bold', color=color)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cols, fontsize=10)
    ax1.set_ylabel('Height (voxels)', fontsize=11, fontweight='bold')
    ax1.set_title('Column Heights: Real vs Pseudo-Healthy', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, facecolor='white', edgecolor='#ccc', loc='lower left')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    # Panel 2: RHLV with Genant thresholds
    ax2 = axes[1]
    ax2.set_facecolor(C_BG)
    bar_colors = [C_DIFF if r < GENANT_T1 else C_WARN if r < GENANT_T2 else C_REAL for r in rhlv]
    ax2.bar(cols, rhlv * 100, color=bar_colors, alpha=0.85, edgecolor='#ccc', width=0.6)
    for thr, label, style in [(GENANT_T1*100, f'G1 ({GENANT_T1*100:.0f}%)', '--'), 
                              (GENANT_T2*100, f'G2 ({GENANT_T2*100:.0f}%)', '-'), 
                              (GENANT_T3*100, f'G3 ({GENANT_T3*100:.0f}%)', '-')]:
        ax2.axhline(thr, color='black', linestyle=style, linewidth=1, alpha=0.4)
        ax2.text(2.55, thr, label, fontsize=8, va='bottom', color='black', alpha=0.6)
    ax2.set_ylabel('RHLV (%)', fontsize=11, fontweight='bold')
    ax2.set_title('RHLV per Column + Genant Thresholds', fontsize=13, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # Panel 3: Height profile at mid-sagittal (The Contiguous Core)
    ax3 = axes[2]
    ax3.set_facecolor(C_BG)
    
    # Pick the slice closest to LR center for clean mid-sagittal illustration
    z_mid = int(fake.shape[2] // 2)
    h_r_prof = np.count_nonzero(real[:, :, z_mid], axis=0).astype(float)
    h_f_prof = np.count_nonzero(fake[:, :, z_mid], axis=0).astype(float)
    ap_range = np.arange(len(h_r_prof))
    
    ax3.fill_between(ap_range, h_f_prof, color=C_FAKE, alpha=0.2)
    ax3.fill_between(ap_range, h_r_prof, color=C_REAL, alpha=0.2)
    ax3.plot(ap_range, h_f_prof, color=C_FAKE, linewidth=2, label='Pseudo-healthy')
    ax3.plot(ap_range, h_r_prof, color=C_REAL, linewidth=2, label='Real')
    ax3.fill_between(ap_range, h_r_prof, h_f_prof, where=h_f_prof > h_r_prof, color=C_DIFF, alpha=0.3, label='Height loss')
    
    # The Contiguous Thirds Logic for Visualization
    if h_f_prof.any():
        max_h_prof = h_f_prof.max()
        nz_valid = np.where(h_f_prof >= max_h_prof * 0.60)[0]
        
        if len(nz_valid) >= 3:
            col_min, col_max = nz_valid[0], nz_valid[-1]
            plateau_width = col_max - col_min + 1
            
            w_third = plateau_width // 3
            w_remainder = plateau_width % 3
            
            # Symmetrical thirds logic matching compute_mask_pair_features
            t1 = col_min + w_third
            t2 = t1 + w_third + (1 if w_remainder > 0 else 0)
            
            regions = [
                (col_min, t1, cols[0], '#e74c3c'),
                (t1, t2, cols[1], '#f39c12'),
                (t2, col_max + 1, cols[2], '#3498db')
            ]
            
            for start, end, lab, c in regions:
                ax3.axvspan(start, end, color=c, alpha=0.15)
                center = (start + end) // 2
                ax3.text(center, max(h_f_prof.max(), h_r_prof.max()) * 1.02, lab,
                         ha='center', fontsize=9, fontweight='bold', color=c)
                
            ax3.axvline(col_min, color='black', linestyle='--', alpha=0.8, label='60% Core Bound')
            ax3.axvline(col_max, color='black', linestyle='--', alpha=0.8)
            
    ax3.set_xlabel('Anterior → Posterior Axis (Voxels)', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Height (voxels)', fontsize=11, fontweight='bold')
    ax3.set_title('Contiguous Full-Core Thirds (No Blind Spots)', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=9, facecolor='white', edgecolor='#ccc', loc='lower center', bbox_to_anchor=(0.5, -0.35), ncol=2)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    rhlv_max = float(np.max(rhlv))
    fig.suptitle(f'RHLV Computation — {vertebra_id}  |  Max RHLV = {rhlv_max*100:.1f}%',
                 fontsize=14, fontweight='bold', y=1.05)
    plt.tight_layout()
    
    if plot_path:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved RHLV diagnostic panel to: {plot_path}")
        
    if show:
        plt.show()
    else:
        plt.close()


def visualize_blind_spots_comparison(
    real_mask: np.ndarray,
    fake_mask: np.ndarray,
    cfg: RHLVConfig | None = None,
    plot_path: str | None = None,
    show: bool = True,
    vertebra_id: str = "Vertebra_Sample",
):
    """
    Renders and saves a beautiful 2-row clinical comparison dashboard
    demonstrating "The Flaw of Sparse Blocks: Unmeasured Blind Spots"
    versus "The Solution: Contiguous Full-Core Thirds".
    """
    import matplotlib.pyplot as plt
    cfg = cfg or RHLVConfig()
    
    # 1. Aligned profile representations
    real = _move_to_siaplr(real_mask, cfg)
    fake = _move_to_siaplr(fake_mask, cfg)
    
    # Pick the slice closest to LR center for clean mid-sagittal illustration
    z_mid = int(fake.shape[2] // 2)
    h_r_prof = np.count_nonzero(real[:, :, z_mid], axis=0).astype(float)
    h_f_prof = np.count_nonzero(fake[:, :, z_mid], axis=0).astype(float)
    ap_range = np.arange(len(h_r_prof))
    
    # Professional, color-blind friendly palette
    C_FAKE = '#74c476'  # Soft clinical green
    C_REAL = '#2c3e50'  # Dark slate
    C_ANT = '#e41a1c'   # Strong Red
    C_MID = '#ff7f00'   # Strong Orange
    C_POST = '#377eb8'  # Strong Blue
    C_GAP = '#ffe119'   # Bright Yellow for highlighting blind spots
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 12), facecolor='white')
    
    for ax in axes:
        ax.set_facecolor('#f8f9fa')
        ax.fill_between(ap_range, h_f_prof, color=C_FAKE, alpha=0.2)
        ax.plot(ap_range, h_f_prof, color=C_FAKE, linewidth=3, label='Pseudo-healthy Template')
        ax.fill_between(ap_range, h_r_prof, color=C_REAL, alpha=0.15)
        ax.plot(ap_range, h_r_prof, color=C_REAL, linewidth=2.5, label='Real (Fractured)')
        ax.set_ylabel('Height (Voxels)', fontsize=12, fontweight='bold')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
    # Find the valid core
    fake_peak = float(h_f_prof.max())
    valid_cols = np.where(h_f_prof >= 0.60 * fake_peak)[0]  # Match the 60% core threshold
    
    if valid_cols.size > 3:
        ap_min, ap_max = int(valid_cols.min()), int(valid_cols.max())
        plateau_width = ap_max - ap_min + 1
        
        # Draw the Core Boundaries on both plots
        for ax in axes:
            ax.axhline(0.60 * fake_peak, color='black', linestyle='--', alpha=0.5, label='60% Core Cutoff')
            ax.axvline(ap_min, color='black', linestyle='-', linewidth=2, alpha=0.6)
            ax.axvline(ap_max, color='black', linestyle='-', linewidth=2, alpha=0.6)
            ax.text(ap_min - 0.5, fake_peak * 1.05, 'Core Start', ha='right', fontsize=10, fontweight='bold')
            ax.text(ap_max + 0.5, fake_peak * 1.05, 'Core End', ha='left', fontsize=10, fontweight='bold')
            
        # =====================================================================
        # PANEL 1: THE PROBLEM (Sparse Blocks with Blind Spots)
        # =====================================================================
        ax = axes[0]
        ax.set_title('The Flaw of Sparse Blocks: Unmeasured "Blind Spots"', fontsize=15, fontweight='bold', color='#c0392b')
        
        # Draw old legacy sparse 20% width blocks
        block_w = max(1, int(round(plateau_width * 0.20)))
        centers = [ap_min + plateau_width // 6, ap_min + plateau_width // 2, ap_max - plateau_width // 6]
        colors = [C_ANT, C_MID, C_POST]
        labels = ['Anterior Block (20%)', 'Middle Block (20%)', 'Posterior Block (20%)']
        
        blocks = []
        for center, color, label in zip(centers, colors, labels):
            start = max(0, center - block_w // 2)
            end = min(len(h_f_prof), start + block_w)
            blocks.append((start, end))
            ax.axvspan(start, end, color=color, alpha=0.35, label=label)
            ax.axvline(center, color=color, linestyle=':', linewidth=2)
            
        # Highlight the dangerous gaps
        if len(blocks) >= 3:
            ax.axvspan(blocks[0][1], blocks[1][0], color=C_GAP, alpha=0.4, hatch='//', label='BLIND SPOT (Unmeasured)')
            ax.axvspan(blocks[1][1], blocks[2][0], color=C_GAP, alpha=0.4, hatch='//')
            
        # =====================================================================
        # PANEL 2: THE SOLUTION (Contiguous Full-Core Thirds)
        # =====================================================================
        ax = axes[1]
        ax.set_title('The Solution: Contiguous Full-Core Thirds (100% Plateau Coverage)', fontsize=15, fontweight='bold', color='#27ae60')
        ax.set_xlabel('Anterior → Posterior Axis (Voxels)', fontsize=12, fontweight='bold')
        
        w_third = plateau_width // 3
        w_remainder = plateau_width % 3
        
        a_start = ap_min
        a_end = a_start + w_third
        m_start = a_end
        m_end = m_start + w_third + (1 if w_remainder > 0 else 0)
        p_start = m_end
        p_end = ap_max + 1
        
        ax.axvspan(a_start, a_end, color=C_ANT, alpha=0.35, label='Anterior 1/3 (Contiguous)')
        ax.axvline(a_end, color='white', linewidth=2)  # Distinct separator
        
        ax.axvspan(m_start, m_end, color=C_MID, alpha=0.35, label='Middle 1/3 (Contiguous)')
        ax.axvline(m_end, color='white', linewidth=2)  # Distinct separator
        
        ax.axvspan(p_start, p_end, color=C_POST, alpha=0.35, label='Posterior 1/3 (Contiguous)')
        
    # Move legends to a clean location outside the plotting area
    for ax in axes:
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=4, framealpha=0.9, facecolor='white', edgecolor='#ccc')
        
    fig.suptitle(f'Diagnostic Verification: Sparse vs Contiguous BBox — {vertebra_id}',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.4)  # Add space between plots for legends
    
    if plot_path:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"[OK] Saved blind spots comparison to: {plot_path}")
        
    if show:
        plt.show()
    else:
        plt.close()
