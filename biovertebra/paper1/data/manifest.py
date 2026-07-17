from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from biovertebra.core.records import load_grade_records
from biovertebra.measurements.masks import resolve_mask_path

from .folds import attach_folds
from .variants import enabled_dataset_variants, mask_policy, spacing_values, target_id_from_case_id


def _enabled_pseudo_sets(cfg: dict) -> list[dict]:
    sets = cfg.get("pseudo_mask_sets", []) or []
    if isinstance(sets, dict):
        sets = [{"name": name, **value} if isinstance(value, dict) else {"name": name, "path": value} for name, value in sets.items()]
    items = [dict(item) for item in sets if item.get("enabled", True)]
    if _include_generated_pseudo_sets(cfg):
        known = {str(item.get("name")) for item in items}
        for item in _generated_pseudo_sets(cfg):
            if item.get("enabled", True) and str(item.get("name")) not in known:
                items.append(dict(item))
                known.add(str(item.get("name")))
    return items


def _include_generated_pseudo_sets(cfg: dict) -> bool:
    if (cfg.get("features", {}) or {}).get("include_generated_pseudo_mask_sets") is False:
        return False
    if (cfg.get("inference", {}) or {}).get("include_generated_pseudo_mask_sets") is False:
        return False
    return True


def _generated_pseudo_sets(cfg: dict) -> list[dict]:
    output_root = cfg.get("output_root") or cfg.get("project", {}).get("output_root")
    if not output_root:
        return []
    path = Path(output_root) / "02_inference" / "pseudo_mask_sets.generated.yaml"
    if not path.exists():
        return []
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:
        return []
    sets = payload.get("pseudo_mask_sets", []) or []
    if isinstance(sets, dict):
        sets = [{"name": name, **value} if isinstance(value, dict) else {"name": name, "path": value} for name, value in sets.items()]
    return [dict(item) for item in sets if item.get("enabled", True)]


def _records(cfg: dict, variant: dict) -> pd.DataFrame:
    grade_json = variant.get("grade_json") or cfg.get("paths", {}).get("grade_json")
    if not grade_json:
        raise ValueError("paths.grade_json is required")
    records = load_grade_records(grade_json)
    for key in ("all", "thoracic", "lumbar"):
        try:
            records = attach_folds(records, cfg, fold_key=key)
        except Exception:
            if key == "all":
                raise
            records[f"fold_{key}"] = -1
    return records


def build_manifest(cfg: dict) -> pd.DataFrame:
    strict = bool(cfg.get("project", {}).get("strict", False))
    policy = mask_policy(cfg)
    rows = []
    methods = [{"name": "real_only", "path": None, "method_family": "real"}] + _enabled_pseudo_sets(cfg)

    for variant in enabled_dataset_variants(cfg):
        records = _records(cfg, variant)
        real_dir = variant.get("label_dir") or cfg.get("paths", {}).get("real_mask_dir")
        ct_dir = variant.get("ct_dir")
        axes = variant.get("axes", {})
        spacing_source, spacing_si, spacing_ap, spacing_lr = spacing_values(variant)
        crop_shape = "x".join(str(v) for v in variant.get("crop_shape", []) or [])
        for record in records.itertuples(index=False):
            real_path = resolve_mask_path(real_dir, record.case_id) if real_dir else None
            ct_path = resolve_mask_path(ct_dir, record.case_id) if ct_dir else None
            real_exists = real_path is not None and Path(real_path).exists()
            ct_exists = ct_path is not None and Path(ct_path).exists()
            target_id = target_id_from_case_id(record.case_id)
            for method in methods:
                method_name = str(method.get("name", "pseudo"))
                pseudo_dir = method.get("path")
                fold_path_mode = str(method.get("fold_path_mode", "fixed"))
                if fold_path_mode not in {"fixed", "record_fold"}:
                    raise ValueError(
                        f"pseudo set {method_name!r} has unsupported fold_path_mode "
                        f"{fold_path_mode!r}"
                    )
                if pseudo_dir and fold_path_mode == "record_fold":
                    import re
                    remapped = re.sub(r'fold_\d+_', f'fold_{int(record.fold_all)}_', pseudo_dir)
                    if remapped == pseudo_dir:
                        raise ValueError(
                            f"pseudo set {method_name!r} uses record_fold but its path has no "
                            f"fold_N_ component: {pseudo_dir}"
                        )
                    pseudo_dir = remapped
                pseudo_path = resolve_mask_path(pseudo_dir, record.case_id) if pseudo_dir else None
                pseudo_exists = method_name == "real_only" or (pseudo_path is not None and Path(pseudo_path).exists())
                if not real_exists:
                    status = "error" if strict else "warning"
                    reason = "missing_real_mask"
                elif method_name != "real_only" and not pseudo_exists:
                    status = "error" if strict else "warning"
                    reason = "missing_pseudo_mask"
                else:
                    status = "ok"
                    reason = ""
                rows.append(
                    {
                        "dataset_variant": variant["name"],
                        "case_id": record.case_id,
                        "patient_id": record.patient_id,
                        "vertebra_level": record.vertebra_level,
                        "region": record.region,
                        "split": record.split,
                        "true_grade": int(record.true_grade),
                        "target_id": int(target_id),
                        "crop_shape": crop_shape,
                        "si_axis": int(axes.get("si_axis", 0)),
                        "ap_axis": int(axes.get("ap_axis", 1)),
                        "lr_axis": int(axes.get("lr_axis", 2)),
                        "affine_policy": variant.get("affine_policy", "identity_ignore"),
                        "spacing_source": spacing_source,
                        "spacing_si": spacing_si,
                        "spacing_ap": spacing_ap,
                        "spacing_lr": spacing_lr,
                        "ct_path": str(ct_path) if ct_path else "",
                        "ct_exists": bool(ct_exists),
                        "real_mask_path": str(real_path) if real_path else "",
                        "real_mask_exists": bool(real_exists),
                        "method_name": method_name,
                        "pseudo_set": method_name,
                        "pseudo_mask_path": str(pseudo_path) if pseudo_path else "",
                        "pseudo_mask_exists": bool(pseudo_exists),
                        "fake_target_policy": str(method.get("fake_target_policy", policy["fake_target_mode"])),
                        "fold_all": int(record.fold_all),
                        "fold_thoracic": int(getattr(record, "fold_thoracic", -1)),
                        "fold_lumbar": int(getattr(record, "fold_lumbar", -1)),
                        "status": status,
                        "reason": reason,
                    }
                )
    return pd.DataFrame(rows)
