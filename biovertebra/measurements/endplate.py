from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EndplateConfig:
    si_axis: int = 0
    ap_axis: int = 1
    lr_axis: int = 2
    ap_orientation: str = "anterior_low"
    q_low: float = 5.0
    q_high: float = 95.0
    min_column_voxels: int = 1
    landmark_positions: tuple[float, float, float] = (0.20, 0.50, 0.80)
    landmark_names: tuple[str, str, str] = ("anterior", "middle", "posterior")
    edge_trim_fraction: float = 0.10
    min_support_columns: int = 8
    smooth_window: int = 7
    min_valid_lr_slices: int = 3
    clip_negative_loss: bool = True


def _move_to_siaplr(mask: np.ndarray, cfg: EndplateConfig) -> np.ndarray:
    out = np.moveaxis(np.asarray(mask) > 0, (cfg.si_axis, cfg.ap_axis, cfg.lr_axis), (0, 1, 2))
    if cfg.ap_orientation == "anterior_high":
        return out[:, ::-1, :]
    if cfg.ap_orientation != "anterior_low":
        raise ValueError("ap_orientation must be 'anterior_low' or 'anterior_high'")
    return out


def _moving_median(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(float).copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    out = np.full_like(values, np.nan, dtype=float)
    for idx in range(len(values)):
        lo = max(0, idx - pad)
        hi = min(len(values), idx + pad + 1)
        segment = values[lo:hi]
        out[idx] = np.nanmedian(segment) if np.isfinite(segment).any() else np.nan
    return out


def _endplate_curves(sagittal: np.ndarray, cfg: EndplateConfig) -> dict[str, object]:
    _, ap = sagittal.shape
    top = np.full(ap, np.nan, dtype=float)
    bottom = np.full(ap, np.nan, dtype=float)
    for ap_idx in range(ap):
        si = np.flatnonzero(sagittal[:, ap_idx])
        if si.size >= cfg.min_column_voxels:
            top[ap_idx] = np.percentile(si, cfg.q_low)
            bottom[ap_idx] = np.percentile(si, cfg.q_high)

    valid = np.isfinite(top) & np.isfinite(bottom) & ((bottom - top + 1.0) > 0)
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size < cfg.min_support_columns:
        return {"ok": False}

    start = int(valid_idx.min())
    end = int(valid_idx.max())
    trim = max(1, int(round((end - start + 1) * cfg.edge_trim_fraction)))
    support_start = min(end, start + trim)
    support_end = max(support_start, end - trim)
    support = np.arange(support_start, support_end + 1)
    support = support[valid[support]]
    if support.size < cfg.min_support_columns:
        return {"ok": False}

    x_valid = np.flatnonzero(valid)
    x_all = np.arange(ap)
    top_interp = np.interp(x_all, x_valid, top[x_valid])
    bottom_interp = np.interp(x_all, x_valid, bottom[x_valid])
    return {
        "ok": True,
        "top": _moving_median(top_interp, cfg.smooth_window),
        "bottom": _moving_median(bottom_interp, cfg.smooth_window),
        "support_start": int(support_start),
        "support_end": int(support_end),
    }


def measure_endplate_landmark_heights(mask: np.ndarray, cfg: EndplateConfig | None = None) -> dict[str, float]:
    cfg = cfg or EndplateConfig()
    moved = _move_to_siaplr(mask, cfg)
    _, ap, lr = moved.shape
    values = {name: [] for name in cfg.landmark_names}
    valid_slices = 0

    for lr_idx in range(lr):
        curves = _endplate_curves(moved[:, :, lr_idx], cfg)
        if not curves.get("ok"):
            continue
        start = int(curves["support_start"])
        end = int(curves["support_end"])
        if end <= start:
            continue
        valid_slices += 1
        for name, position in zip(cfg.landmark_names, cfg.landmark_positions):
            ap_float = start + float(position) * (end - start)
            top = np.interp(ap_float, np.arange(ap), curves["top"])
            bottom = np.interp(ap_float, np.arange(ap), curves["bottom"])
            height = bottom - top + 1.0
            if np.isfinite(height) and height > 0:
                values[name].append(float(height))

    out: dict[str, float] = {}
    all_values: list[float] = []
    for name in cfg.landmark_names:
        arr = np.asarray(values[name], dtype=float)
        out[f"endplate_height_{name}"] = float(np.nanmedian(arr)) if np.isfinite(arr).any() else np.nan
        out[f"endplate_height_{name}_mean"] = float(np.nanmean(arr)) if np.isfinite(arr).any() else np.nan
        out[f"endplate_n_slices_{name}"] = int(np.isfinite(arr).sum())
        all_values.extend([float(x) for x in arr if np.isfinite(x)])

    all_arr = np.asarray(all_values, dtype=float)
    out["endplate_height_mean"] = float(np.nanmean(all_arr)) if np.isfinite(all_arr).any() else np.nan
    out["endplate_height_median"] = float(np.nanmedian(all_arr)) if np.isfinite(all_arr).any() else np.nan
    out["endplate_height_min"] = float(np.nanmin(all_arr)) if np.isfinite(all_arr).any() else np.nan
    out["endplate_height_max"] = float(np.nanmax(all_arr)) if np.isfinite(all_arr).any() else np.nan
    out["endplate_valid_lr_slices"] = int(valid_slices)
    out["endplate_reliable"] = int(valid_slices >= cfg.min_valid_lr_slices)
    return out


def compute_endplate_pair_features(real_mask: np.ndarray, fake_mask: np.ndarray, cfg: EndplateConfig | None = None) -> dict[str, float]:
    cfg = cfg or EndplateConfig()
    real = measure_endplate_landmark_heights(real_mask, cfg)
    fake = measure_endplate_landmark_heights(fake_mask, cfg)
    out: dict[str, float] = {}
    for key, value in real.items():
        out[f"real_{key}"] = value
    for key, value in fake.items():
        out[f"fake_{key}"] = value

    losses = []
    for name in cfg.landmark_names:
        real_h = real.get(f"endplate_height_{name}", np.nan)
        fake_h = fake.get(f"endplate_height_{name}", np.nan)
        if np.isfinite(real_h) and np.isfinite(fake_h) and fake_h > 1e-8:
            loss = (fake_h - real_h) / fake_h
            if cfg.clip_negative_loss:
                loss = float(np.clip(loss, 0.0, 1.0))
            losses.append(float(loss))
        else:
            loss = np.nan
        out[f"endplate_rhlv_{name}"] = loss
        out[f"endplate_height_loss_pct_{name}"] = loss * 100.0 if np.isfinite(loss) else np.nan

    out["endplate_rhlv_mean"] = float(np.nanmean(losses)) if losses else np.nan
    out["endplate_rhlv_max"] = float(np.nanmax(losses)) if losses else np.nan
    out["endplate_height_loss_pct_max"] = out["endplate_rhlv_max"] * 100.0 if np.isfinite(out["endplate_rhlv_max"]) else np.nan
    out["endplate_wedge_index"] = out.get("endplate_rhlv_anterior", np.nan) - out.get("endplate_rhlv_posterior", np.nan)
    out["endplate_biconcavity_index"] = out.get("endplate_rhlv_middle", np.nan) - np.nanmean(
        [out.get("endplate_rhlv_anterior", np.nan), out.get("endplate_rhlv_posterior", np.nan)]
    )
    return out


def genant_rule_grade(rhlv_max: float, t1: float = 0.20, t2: float = 0.25, t3: float = 0.40) -> int:
    if not np.isfinite(rhlv_max):
        return -1
    if rhlv_max >= t3:
        return 3
    if rhlv_max >= t2:
        return 2
    if rhlv_max >= t1:
        return 1
    return 0
