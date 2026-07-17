from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from biovertebra.measurements.masks import load_mask
from biovertebra.measurements.rhlv import RHLVConfig, compute_mask_pair_features, measure_real_shape
from biovertebra.measurements.endplate import EndplateConfig, compute_endplate_pair_features

from .base import add_level_region_features, feature_missingness
from .masks import isolate_fake_target, isolate_real_target
from biovertebra.paper1.data.variants import mask_policy


PSEUDO_FEATURE_FAMILIES = {"central_rhlv", "focal_rhlv", "endplate_rhlv", "fused_counterfactual", "legacy_rhlv_svm", "original_healthivert_rhlv_svm", "shape_residual_svm", "optimized_rhlv_svm", "grid_ghl_svm", "original_noscale_rhlv_svm", "robust_lr_rhlv_svm", "legacy_aux_rhlv_svm", "real_height_plus_original_healthivert"}
FEATURE_CACHE_VERSION = "legacy_rhlv_svm_v5"


def _real_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = manifest[manifest["method_name"].astype(str) == "real_only"].copy()
    if rows.empty:
        rows = manifest.drop_duplicates("case_id").copy()
    subset = ["dataset_variant", "case_id"] if "dataset_variant" in rows.columns else ["case_id"]
    return rows.drop_duplicates(subset).reset_index(drop=True)


def _key(record) -> tuple[str, str]:
    return (str(getattr(record, "dataset_variant", "default")), str(record.case_id))


def _base_from_record(record, pseudo_set: str, feature_family: str) -> dict:
    return {
        "dataset_variant": _get(record, "dataset_variant", "default"),
        "case_id": _get(record, "case_id"),
        "patient_id": _get(record, "patient_id"),
        "vertebra_level": _get(record, "vertebra_level"),
        "region": _get(record, "region"),
        "split": _get(record, "split"),
        "true_grade": int(_get(record, "true_grade")),
        "target_id": int(_get(record, "target_id", str(_get(record, "case_id")).rsplit("_", 1)[1])),
        "fold_all": int(_get(record, "fold_all")),
        "pseudo_set": pseudo_set,
        "method_name": pseudo_set,
        "feature_family": feature_family,
        "real_mask_path": _clean_path_value(_get(record, "real_mask_path")),
        "pseudo_mask_path": _clean_path_value(_get(record, "pseudo_mask_path", "")),
        "fake_target_policy": _get(record, "fake_target_policy", ""),
        "crop_shape": _get(record, "crop_shape", ""),
        "si_axis": int(_get(record, "si_axis", 0)),
        "ap_axis": int(_get(record, "ap_axis", 1)),
        "lr_axis": int(_get(record, "lr_axis", 2)),
    }


def _get(record, key: str, default=None):
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def _clean_path_value(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value)


def _rhlv_cfg(cfg: dict, record) -> RHLVConfig:
    return RHLVConfig(
        **{
            **cfg.get("features", {}).get("rhlv", {}),
            "si_axis": int(getattr(record, "si_axis", 0)),
            "ap_axis": int(getattr(record, "ap_axis", 1)),
            "lr_axis": int(getattr(record, "lr_axis", 2)),
        }
    )


def _endplate_cfg(cfg: dict, record) -> EndplateConfig:
    return EndplateConfig(
        **{
            **cfg.get("features", {}).get("endplate", {}),
            "si_axis": int(getattr(record, "si_axis", 0)),
            "ap_axis": int(getattr(record, "ap_axis", 1)),
            "lr_axis": int(getattr(record, "lr_axis", 2)),
        }
    )


def _runtime_cfg(cfg: dict) -> dict:
    runtime = cfg.get("runtime", {}) or {}
    return {
        "num_workers": max(1, int(runtime.get("num_workers", 1) or 1)),
        "chunk_size": max(1, int(runtime.get("chunk_size", 16) or 16)),
        "write_case_cache": bool(runtime.get("write_case_cache", True)),
        "fail_fast": bool(runtime.get("fail_fast", False)),
    }


def _safe_cache_name(value: object) -> str:
    text = str(value)
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in text)


def _file_signature(path: str | Path | None) -> dict:
    path = _clean_path_value(path)
    if path == "":
        return {"path": ""}
    source = Path(path)
    if not source.exists():
        return {"path": str(source), "exists": False}
    stat = source.stat()
    return {"path": str(source), "exists": True, "mtime_ns": int(stat.st_mtime_ns), "size": int(stat.st_size)}


def _cache_key(record: dict, cfg: dict, pseudo_set: str, feature_family: str) -> str:
    payload = {
        "case_id": record.get("case_id"),
        "dataset_variant": record.get("dataset_variant", "default"),
        "pseudo_set": pseudo_set,
        "feature_family": feature_family,
        "real_mask": _file_signature(record.get("real_mask_path")),
        "pseudo_mask": _file_signature(record.get("pseudo_mask_path")),
        "target_id": record.get("target_id"),
        "fake_target_policy": record.get("fake_target_policy"),
        "axes": {key: record.get(key) for key in ("si_axis", "ap_axis", "lr_axis")},
        "features": cfg.get("features", {}),
        "mask_policy": mask_policy(cfg),
        "feature_cache_version": FEATURE_CACHE_VERSION,
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _cache_path(out: Path, base: dict) -> Path:
    return (
        out
        / "cache"
        / _safe_cache_name(base.get("dataset_variant", "default"))
        / _safe_cache_name(base.get("pseudo_set", "unknown"))
        / f"{_safe_cache_name(base.get('case_id', 'case'))}.json"
    )


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _read_cache(path: Path, key: str) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if payload.get("cache_key") != key:
        return None
    return {"row": payload.get("row"), "status": payload.get("status")}


def _write_cache(path: Path, key: str, row: dict | None, status: dict) -> None:
    _atomic_write_json(path, {"cache_key": key, "row": row, "status": status})


def _finish_row(row: dict, record: dict) -> dict:
    add_level_region_features(row, record.get("vertebra_level"), record.get("region"))
    return row


def _extract_one_record(record: dict, cfg: dict, out_dir: str) -> dict:
    out = Path(out_dir)
    policy = mask_policy(cfg)
    enabled = set(cfg.get("features", {}).get("enabled", []) or ["real_height"])
    pseudo_set = str(record.get("pseudo_set", record.get("method_name", "real_only")))
    is_real = pseudo_set == "real_only" or str(record.get("method_name", "")) == "real_only"
    pair_enabled = bool(enabled.intersection(PSEUDO_FEATURE_FAMILIES))
    feature_family = "real_height" if is_real else "fused_counterfactual"
    base = _base_from_record(record, pseudo_set, feature_family)
    cache_key = _cache_key(record, cfg, pseudo_set, feature_family)
    cache_file = _cache_path(out, base)
    if _runtime_cfg(cfg)["write_case_cache"]:
        cached = _read_cache(cache_file, cache_key)
        if cached is not None:
            return {"row": cached["row"], "status": cached["status"], "cache_hit": True}

    row = None
    status = None
    try:
        if not bool(record.get("real_mask_exists", False)):
            status = {**base, "status": "missing_real_mask", "reason": "real mask path was not found"}
            return {"row": None, "status": status, "cache_hit": False}

        if not is_real and not pair_enabled:
            status = {**base, "status": "skipped_pseudo_features_disabled", "reason": "pseudo feature extraction is not enabled"}
            return {"row": None, "status": status, "cache_hit": False}

        if not is_real and not bool(record.get("pseudo_mask_exists", False)):
            status = {**base, "status": "missing_pseudo_mask", "reason": "pseudo mask path was not found"}
            return {"row": None, "status": status, "cache_hit": False}

        raw_real = load_mask(_clean_path_value(record.get("real_mask_path", "")))
        real_target, real_warnings = isolate_real_target(raw_real, str(record.get("case_id")), policy["real_target_mode"])
        rhlv_cfg = _rhlv_cfg(cfg, record)

        if is_real:
            features = measure_real_shape(real_target, rhlv_cfg)
            if features.get("real_volume", 0.0) <= 0:
                status = {**base, "status": "empty_target_mask", "reason": "target_id not present in real mask"}
                return {"row": None, "status": status, "cache_hit": False}
            row = _finish_row({**base, **features}, record)
            status = {**base, "status": "ok", "reason": ";".join(real_warnings)}
            return {"row": row, "status": status, "cache_hit": False}

        raw_fake = load_mask(_clean_path_value(record.get("pseudo_mask_path", "")))
        fake_target, warnings, selected_policy = isolate_fake_target(
            raw_fake,
            str(record.get("case_id")),
            str(record.get("fake_target_policy", policy["fake_target_mode"]) or policy["fake_target_mode"]),
            allowed_modes=policy.get("fake_target_allowed_modes"),
            warn_on_largest_component=bool(policy.get("largest_component_fallback_warn", True)),
        )
        features = compute_mask_pair_features(real_target, fake_target, rhlv_cfg)
        if "endplate_rhlv" in enabled or "fused_counterfactual" in enabled:
            try:
                features.update(compute_endplate_pair_features(real_target, fake_target, _endplate_cfg(cfg, record)))
            except Exception as exc:
                warnings.append(f"endplate_feature_error:{exc}")
        row = _finish_row({**base, **features, "fake_target_policy_used": selected_policy}, record)
        status = {**base, "status": "ok", "reason": ";".join(warnings), "fake_target_policy_used": selected_policy}
        return {"row": row, "status": status, "cache_hit": False}
    except Exception as exc:
        status_name = "feature_error" if is_real else "pseudo_feature_error"
        status = {**base, "status": status_name, "reason": str(exc)}
        return {"row": None, "status": status, "cache_hit": False, "error": str(exc)}
    finally:
        if status is not None and _runtime_cfg(cfg)["write_case_cache"]:
            _write_cache(cache_file, cache_key, row, status)


def _run_records(records: list[dict], cfg: dict, out: Path) -> list[dict]:
    runtime = _runtime_cfg(cfg)
    if runtime["num_workers"] <= 1 or len(records) <= 1:
        return [_extract_one_record(record, cfg, str(out)) for record in records]

    results: list[dict | None] = [None] * len(records)
    with ProcessPoolExecutor(max_workers=runtime["num_workers"]) as executor:
        futures = {executor.submit(_extract_one_record, record, cfg, str(out)): index for index, record in enumerate(records)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return [result for result in results if result is not None]


def extract_real_height_features(cfg: dict, manifest: pd.DataFrame, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    strict = bool(cfg.get("project", {}).get("strict", False))
    fail_fast = _runtime_cfg(cfg)["fail_fast"]

    records = manifest.to_dict(orient="records")
    results = _run_records(records, cfg, out)
    rows = [result["row"] for result in results if result.get("row") is not None]
    status_rows = [result["status"] for result in results if result.get("status") is not None]

    failing = [row for row in status_rows if str(row.get("status", "")).endswith("error") or str(row.get("status")) in {"missing_real_mask", "empty_target_mask"}]
    if failing and (strict or fail_fast):
        first = failing[0]
        raise RuntimeError(f"Feature extraction failed for {first.get('case_id')}: {first.get('status')} - {first.get('reason')}")

    measurements = pd.DataFrame(rows)
    status = pd.DataFrame(status_rows)
    _atomic_to_csv(measurements, out / "measurements.csv")
    _atomic_to_csv(status, out / "measurement_status.csv")
    _atomic_to_csv(feature_missingness(measurements), out / "feature_missingness.csv")

    if measurements.empty:
        _atomic_to_csv(pd.DataFrame(), out / "feature_summary_by_grade.csv")
    else:
        numeric = measurements.select_dtypes(include=["number"]).columns
        numeric = [col for col in numeric if col not in {"true_grade", "vertebra_level", "fold_all"}]
        summary = measurements.groupby("true_grade", dropna=False)[numeric].median().reset_index()
        _atomic_to_csv(summary, out / "feature_summary_by_grade.csv")
        _atomic_to_csv(
            measurements.groupby("dataset_variant", dropna=False)[numeric].median().reset_index(),
            out / "feature_summary_by_dataset_variant.csv",
        )
        _atomic_to_csv(
            measurements.groupby("pseudo_set", dropna=False)[numeric].median().reset_index(),
            out / "feature_summary_by_pseudo_set.csv",
        )
    if measurements.empty:
        _atomic_to_csv(pd.DataFrame(), out / "feature_summary_by_dataset_variant.csv")
        _atomic_to_csv(pd.DataFrame(), out / "feature_summary_by_pseudo_set.csv")

    feature_table = {
        "feature_tables": [
            {
                "name": "real_height",
                "path": str(out / "measurements.csv"),
                "pseudo_set": "real_only",
            }
        ]
    }
    import yaml

    tmp_yaml = out / "feature_tables.generated.yaml.tmp"
    with tmp_yaml.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(feature_table, handle, sort_keys=False)
    tmp_yaml.replace(out / "feature_tables.generated.yaml")
    return {
        "status": "completed",
        "n_measurement_rows": int(len(measurements)),
        "n_status_rows": int(len(status)),
        "output": str(out / "measurements.csv"),
        "output_files": [str(path) for path in out.glob("*") if path.is_file() and not path.name.endswith(".tmp")],
        "n_expected": int(len(status_rows)),
        "n_completed": int(len(status_rows)),
    }
