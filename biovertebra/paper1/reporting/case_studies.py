from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from biovertebra.measurements.masks import load_mask
from biovertebra.paper1.data.variants import mask_policy
from biovertebra.paper1.features.masks import isolate_fake_target, isolate_real_target


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _read_config(root: Path) -> dict[str, Any]:
    path = root / "config_snapshot.yaml"
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _clean_path(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value)


def _path_exists(value: object) -> bool:
    text = _clean_path(value)
    return bool(text) and Path(text).exists()


def _series(df: pd.DataFrame, name: str, default: object = "") -> pd.Series:
    return df[name] if name in df.columns else pd.Series(default, index=df.index)


def _primary_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    if pred.empty:
        return pred
    primary = pred[pred["is_primary"].astype(bool)] if "is_primary" in pred.columns else pred
    return primary.copy()


def _prefer_panel_rows(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    pseudo = _series(out, "pseudo_set", "real_only").astype(str)
    family = _series(out, "feature_family", "").astype(str)
    out["_panel_rank"] = np.where((pseudo.ne("real_only")) | family.ne("real_height"), 0, 1)
    sort_cols = ["_panel_rank"]
    if "confidence" in out.columns:
        out["_confidence_rank"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(-np.inf)
        sort_cols.append("_confidence_rank")
        out = out.sort_values(sort_cols, ascending=[True, False])
    else:
        out = out.sort_values(sort_cols)
    return out.drop(columns=[col for col in ["_panel_rank", "_confidence_rank"] if col in out.columns]).head(n)


def _comparison_cases(primary: pd.DataFrame, *, improves: bool, n: int) -> pd.DataFrame:
    if primary.empty or not {"dataset_variant", "case_id", "feature_family", "true_grade", "pred_grade"}.issubset(primary.columns):
        return pd.DataFrame()
    real = primary[primary["feature_family"].astype(str).eq("real_height")].copy()
    pseudo = primary[primary["feature_family"].astype(str).ne("real_height")].copy()
    if real.empty or pseudo.empty:
        return pd.DataFrame()
    keys = ["dataset_variant", "case_id"]
    merged = pseudo.merge(
        real[keys + ["pred_grade"]],
        on=keys,
        how="inner",
        suffixes=("", "_real"),
    )
    if merged.empty:
        return pd.DataFrame()
    true_grade = merged["true_grade"].astype(int)
    pseudo_err = (merged["pred_grade"].astype(int) - true_grade).abs()
    real_err = (merged["pred_grade_real"].astype(int) - true_grade).abs()
    query = merged[pseudo_err.lt(real_err) if improves else pseudo_err.gt(real_err)].copy()
    if query.empty:
        return query
    query["_delta_abs_error"] = pseudo_err.loc[query.index] - real_err.loc[query.index]
    return query.sort_values("_delta_abs_error", ascending=improves).drop(columns=["_delta_abs_error"]).head(n)


def _fallback_cases(primary: pd.DataFrame, status: pd.DataFrame, n: int) -> pd.DataFrame:
    if primary.empty or status.empty:
        return pd.DataFrame()
    if not {"dataset_variant", "case_id", "pseudo_set"}.issubset(primary.columns) or not {"dataset_variant", "case_id", "pseudo_set"}.issubset(status.columns):
        return pd.DataFrame()
    reason = _series(status, "reason", "").astype(str).str.contains("largest_component", case=False, regex=False)
    policy = _series(status, "fake_target_policy_used", "").astype(str).eq("largest_component_nonzero")
    fallback = status[reason | policy].copy()
    if fallback.empty:
        return pd.DataFrame()
    keys = ["dataset_variant", "case_id", "pseudo_set"]
    return primary.merge(fallback[keys].drop_duplicates(), on=keys, how="inner").head(n)


def _prediction_summaries(primary: pd.DataFrame) -> pd.DataFrame:
    if primary.empty or not {"dataset_variant", "case_id"}.issubset(primary.columns):
        return pd.DataFrame()
    rows = []
    for keys, group in primary.groupby(["dataset_variant", "case_id"], dropna=False):
        real = group[group.get("feature_family", pd.Series("", index=group.index)).astype(str).eq("real_height")]
        pseudo = group[group.get("feature_family", pd.Series("", index=group.index)).astype(str).ne("real_height")]
        row = {"dataset_variant": keys[0], "case_id": keys[1]}
        if not real.empty and "pred_grade" in real.columns:
            row["real_pred_grade"] = real.iloc[0]["pred_grade"]
        if not pseudo.empty and "pred_grade" in pseudo.columns:
            row["pseudo_pred_grade"] = pseudo.iloc[0]["pred_grade"]
        rows.append(row)
    return pd.DataFrame(rows)


def _select_cases(pred: pd.DataFrame, measurements: pd.DataFrame, status: pd.DataFrame, max_cases: int) -> pd.DataFrame:
    if pred.empty or max_cases <= 0:
        return pd.DataFrame()
    primary = _primary_predictions(pred)
    if primary.empty:
        return pd.DataFrame()
    primary["correct"] = primary["true_grade"].astype(int) == primary["pred_grade"].astype(int)
    per_group = max(1, max_cases // 8)
    groups = []
    selections = [
        ("correct_grade0", primary[(primary["correct"]) & (primary["true_grade"].astype(int) == 0)]),
        ("correct_grade_ge2", primary[(primary["correct"]) & (primary["true_grade"].astype(int) >= 2)]),
        ("high_confidence_wrong", primary[~primary["correct"]]),
        ("pseudo_improves", _comparison_cases(primary, improves=True, n=per_group)),
        ("pseudo_worsens", _comparison_cases(primary, improves=False, n=per_group)),
        ("severe_lumbar", primary[(primary["true_grade"].astype(int) >= 2) & (_series(primary, "region").astype(str) == "lumbar")]),
        ("severe_thoracic", primary[(primary["true_grade"].astype(int) >= 2) & (_series(primary, "region").astype(str) == "thoracic")]),
        ("fake_mask_fallback", _fallback_cases(primary, status, per_group)),
    ]
    for label, query in selections:
        part = _prefer_panel_rows(query, per_group).copy()
        if not part.empty:
            part["selection_reason"] = label
            groups.append(part)
    if not groups:
        return pd.DataFrame()
    selected = pd.concat(groups, ignore_index=True)
    subset = [col for col in ["dataset_variant", "case_id", "pseudo_set"] if col in selected.columns]
    if subset:
        selected = selected.drop_duplicates(subset, keep="first")
    selected = selected.head(max_cases)

    if not measurements.empty:
        keys = [col for col in ["dataset_variant", "case_id", "pseudo_set"] if col in selected.columns and col in measurements.columns]
        if keys:
            measurement_cols = keys + [
                col
                for col in measurements.columns
                if col not in selected.columns or col in {"real_mask_path", "pseudo_mask_path", "fake_target_policy", "fake_target_policy_used"}
            ]
            selected = selected.merge(measurements[measurement_cols].drop_duplicates(keys), on=keys, how="left", suffixes=("", "_feature"))
    summaries = _prediction_summaries(primary)
    if not summaries.empty:
        selected = selected.merge(summaries, on=["dataset_variant", "case_id"], how="left")
    return selected


def _central_slice(mask: np.ndarray, axis: int = 0) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim < 3:
        return np.squeeze(arr)
    coords = np.where(arr)
    if len(coords[axis]):
        index = int(round((int(coords[axis].min()) + int(coords[axis].max())) / 2))
    else:
        index = arr.shape[axis] // 2
    return np.take(arr, index, axis=axis)


def _normalize_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=float)
    if arr.size == 0:
        return arr
    lo = np.nanpercentile(arr, 1)
    hi = np.nanpercentile(arr, 99)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(arr, dtype=float)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _overlay(real_slice: np.ndarray, pseudo_slice: np.ndarray) -> np.ndarray:
    real = np.asarray(real_slice, dtype=bool)
    pseudo = np.asarray(pseudo_slice, dtype=bool)
    rgb = np.zeros(real.shape + (3,), dtype=float)
    rgb[..., 0] = real
    rgb[..., 1] = pseudo
    rgb[..., 2] = pseudo
    return rgb


def _height_profile(mask: np.ndarray, axis: int = 0) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim < 3:
        return arr.astype(float).ravel()
    axes = tuple(idx for idx in range(arr.ndim) if idx != axis)
    return arr.sum(axis=axes).astype(float)


def _metadata_lines(row, *, fallback: str | None = None) -> list[str]:
    lines = [
        f"Case: {getattr(row, 'case_id', '')}",
        f"Level: {getattr(row, 'vertebra_level', '')}",
        f"Region: {getattr(row, 'region', '')}",
        f"True grade: {getattr(row, 'true_grade', '')}",
        f"Real pred: {getattr(row, 'real_pred_grade', '')}",
        f"Pseudo pred: {getattr(row, 'pseudo_pred_grade', '')}",
        f"Reason: {getattr(row, 'selection_reason', '')}",
    ]
    if fallback:
        lines.append(f"Fallback: {fallback}")
    for feature in ("central_rhlv_max", "focal_rhlv_max", "endplate_rhlv_max", "pair_volume_deficit_pct", "pair_dice_3d"):
        if hasattr(row, feature):
            value = getattr(row, feature)
            if pd.notna(value):
                lines.append(f"{feature}: {float(value):.3f}")
    return lines


def _render_text_fallback(row, path: Path, reason: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axis("off")
    ax.text(0.02, 0.98, "\n".join(_metadata_lines(row, fallback=reason)), va="top", ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _load_targets(row, cfg: dict) -> tuple[np.ndarray, np.ndarray, str | None]:
    policy = mask_policy(cfg)
    case_id = str(getattr(row, "case_id"))
    real_path = _clean_path(getattr(row, "real_mask_path", ""))
    pseudo_path = _clean_path(getattr(row, "pseudo_mask_path", ""))
    if not real_path or not Path(real_path).exists():
        return np.array([]), np.array([]), "real mask unavailable"
    if not pseudo_path or not Path(pseudo_path).exists():
        return np.array([]), np.array([]), "pseudo mask unavailable"
    raw_real = load_mask(real_path)
    raw_pseudo = load_mask(pseudo_path)
    real_target, _ = isolate_real_target(raw_real, case_id, policy["real_target_mode"])
    fake_policy = _clean_path(getattr(row, "fake_target_policy", "")) or policy["fake_target_mode"]
    pseudo_target, warnings, selected_policy = isolate_fake_target(
        raw_pseudo,
        case_id,
        fake_policy,
        allowed_modes=policy.get("fake_target_allowed_modes"),
        warn_on_largest_component=bool(policy.get("largest_component_fallback_warn", True)),
    )
    reason = ";".join(warnings) if warnings else None
    if selected_policy == "largest_component_nonzero" and not reason:
        reason = "largest_component_nonzero"
    return real_target, pseudo_target, reason


def _render_mask_panel(row, path: Path, cfg: dict) -> bool:
    import matplotlib.pyplot as plt

    try:
        real_target, pseudo_target, warning = _load_targets(row, cfg)
        if real_target.size == 0 or pseudo_target.size == 0:
            _render_text_fallback(row, path, warning or "masks unavailable")
            return False
    except Exception as exc:
        _render_text_fallback(row, path, f"mask rendering unavailable: {exc}")
        return False

    si_axis = int(getattr(row, "si_axis", 0) if pd.notna(getattr(row, "si_axis", 0)) else 0)
    lr_axis = int(getattr(row, "lr_axis", 2) if pd.notna(getattr(row, "lr_axis", 2)) else 2)
    
    real_slice = _central_slice(real_target, lr_axis)
    pseudo_slice = _central_slice(pseudo_target, lr_axis)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for ax in axes.ravel():
        ax.axis("off")

    axes[0, 0].imshow(real_slice, cmap="gray", interpolation="nearest")
    axes[0, 0].set_title("Real target")
    axes[0, 1].imshow(pseudo_slice, cmap="gray", interpolation="nearest")
    axes[0, 1].set_title("Pseudo target")
    axes[0, 2].imshow(_overlay(real_slice, pseudo_slice), interpolation="nearest")
    axes[0, 2].set_title("Overlay")

    ct_path = _clean_path(getattr(row, "ct_path", ""))
    if ct_path and Path(ct_path).exists():
        try:
            ct_slice = _central_slice(load_mask(ct_path), lr_axis)
            axes[1, 0].imshow(_normalize_image(ct_slice), cmap="gray", interpolation="nearest")
            axes[1, 0].set_title("CT")
        except Exception:
            axes[1, 0].imshow(_overlay(real_slice, pseudo_slice), interpolation="nearest")
            axes[1, 0].set_title("Target overlay")
    else:
        axes[1, 0].imshow(_overlay(real_slice, pseudo_slice), interpolation="nearest")
        axes[1, 0].set_title("Target overlay")

    real_profile = _height_profile(real_target, si_axis)
    pseudo_profile = _height_profile(pseudo_target, si_axis)
    axes[1, 1].axis("on")
    axes[1, 1].plot(real_profile, label="real", color="#d62728")
    axes[1, 1].plot(pseudo_profile, label="pseudo", color="#17becf")
    axes[1, 1].set_title("Height profile")
    axes[1, 1].legend(fontsize=7)
    axes[1, 1].tick_params(labelsize=7)

    axes[1, 2].text(0.02, 0.98, "\n".join(_metadata_lines(row, fallback=warning)), va="top", ha="left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def select_case_studies(out_root: str | Path, max_cases: int = 40) -> dict:
    root = Path(out_root)
    case_dir = root / "05_figures" / "case_studies"
    case_dir.mkdir(parents=True, exist_ok=True)
    predictions = []
    for path in sorted((root / "04_evaluation").glob("predictions_*.csv")):
        table = _read(path)
        if not table.empty:
            predictions.append(table)
    pred = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    measurements = _read(root / "03_features" / "measurements.csv")
    status = _read(root / "03_features" / "measurement_status.csv")
    selected = _select_cases(pred, measurements, status, max_cases)
    selected.to_csv(case_dir / "selected_cases.csv", index=False)

    rendered = 0
    fallbacks = 0
    cfg = _read_config(root)
    if not selected.empty:
        for row in selected.itertuples(index=False):
            case_id = str(getattr(row, "case_id"))
            pseudo_set = str(getattr(row, "pseudo_set", "unknown"))
            path = case_dir / f"{case_id}_{pseudo_set}.png"
            if _path_exists(getattr(row, "real_mask_path", "")) and _path_exists(getattr(row, "pseudo_mask_path", "")):
                rendered_mask = _render_mask_panel(row, path, cfg)
                rendered += int(rendered_mask)
                fallbacks += int(not rendered_mask)
            else:
                _render_text_fallback(row, path, "masks unavailable")
                fallbacks += 1
    return {
        "n_selected": int(len(selected)),
        "n_panels": int(len(list(case_dir.glob("*.png")))),
        "n_mask_panels": int(rendered),
        "n_text_fallback_panels": int(fallbacks),
        "output": str(case_dir / "selected_cases.csv"),
    }
