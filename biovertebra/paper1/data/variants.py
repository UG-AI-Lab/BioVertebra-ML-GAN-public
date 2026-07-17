from __future__ import annotations

from pathlib import Path
from typing import Any


DEFAULT_AXES = {
    "si_axis": 0,
    "si_direction": "inferior_to_superior",
    "ap_axis": 1,
    "ap_direction": "anterior_to_posterior",
    "lr_axis": 2,
    "lr_direction": "left_to_right",
}

DEFAULT_MASK_POLICY = {
    "real_target_mode": "target_id_from_case_id",
    "fake_target_mode": "auto_target_id_or_255",
    "fake_target_allowed_modes": [
        "target_id_from_case_id",
        "value_255",
        "binary_nonzero",
        "largest_component_nonzero",
    ],
    "largest_component_fallback_warn": True,
    "never_use_all_nonzero_as_target": True,
}


def target_id_from_case_id(case_id: str) -> int:
    try:
        return int(str(case_id).rsplit("_", 1)[1])
    except Exception as exc:
        raise ValueError(f"Cannot parse target_id from case_id: {case_id}") from exc


def enabled_dataset_variants(cfg: dict) -> list[dict[str, Any]]:
    variants = [dict(v) for v in cfg.get("dataset_variants", []) or [] if v.get("enabled", True)]
    if variants:
        return [_with_defaults(v, cfg, idx) for idx, v in enumerate(variants)]

    paths = cfg.get("paths", {}) or {}
    name = cfg.get("dataset_variant", "default")
    fallback = {
        "name": name,
        "enabled": True,
        "role": "primary",
        "ct_dir": paths.get("ct_dir", ""),
        "label_dir": paths.get("real_mask_dir", paths.get("label_dir", "")),
        "grade_json": paths.get("grade_json", ""),
        "crop_shape": cfg.get("crop_shape", []),
        "axes": cfg.get("axes", {}),
        "affine_policy": cfg.get("affine_policy", "identity_ignore"),
        "spacing": cfg.get("spacing", {"source": "config", "values": [1.0, 1.0, 1.0], "units": "voxel"}),
    }
    return [_with_defaults(fallback, cfg, 0)]


def primary_dataset_variant(cfg: dict) -> dict[str, Any]:
    variants = enabled_dataset_variants(cfg)
    for variant in variants:
        if str(variant.get("role", "")).lower() == "primary":
            return variant
    return variants[0]


def _with_defaults(variant: dict[str, Any], cfg: dict, idx: int) -> dict[str, Any]:
    out = dict(variant)
    out.setdefault("name", f"variant_{idx}")
    out.setdefault("role", "primary" if idx == 0 else "optional")
    axes = {**DEFAULT_AXES, **(cfg.get("axes", {}) or {}), **(out.get("axes", {}) or {})}
    out["axes"] = axes
    out.setdefault("affine_policy", "identity_ignore")
    out.setdefault("spacing", {"source": "config", "values": [1.0, 1.0, 1.0], "units": "voxel"})
    if "label_dir" not in out and cfg.get("paths", {}).get("real_mask_dir"):
        out["label_dir"] = cfg["paths"]["real_mask_dir"]
    if "grade_json" not in out and cfg.get("paths", {}).get("grade_json"):
        out["grade_json"] = cfg["paths"]["grade_json"]
    if out.get("ct_dir"):
        out["ct_dir"] = str(Path(out["ct_dir"]))
    if out.get("label_dir"):
        out["label_dir"] = str(Path(out["label_dir"]))
    return out


def mask_policy(cfg: dict) -> dict[str, Any]:
    return {**DEFAULT_MASK_POLICY, **(cfg.get("mask_policy", {}) or {})}


def spacing_values(variant: dict[str, Any]) -> tuple[str, float, float, float]:
    spacing = variant.get("spacing", {}) or {}
    values = list(spacing.get("values", [1.0, 1.0, 1.0]))
    while len(values) < 3:
        values.append(1.0)
    return str(spacing.get("source", "config")), float(values[0]), float(values[1]), float(values[2])

