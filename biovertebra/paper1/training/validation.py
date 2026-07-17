from __future__ import annotations


PSEUDO_FEATURE_GROUPS = {"central_rhlv", "focal_rhlv", "endplate_rhlv", "fused_counterfactual", "legacy_rhlv_svm", "original_healthivert_rhlv_svm", "shape_residual_svm", "optimized_rhlv_svm", "grid_ghl_svm", "real_height_plus_original_healthivert", "robust_lr_rhlv_svm", "legacy_aux_rhlv_svm"}


def validate_gan_crop_shape(variant: dict, preset_name: str = "gan") -> dict:
    gan = variant.get("gan_2d_input", {}) or {}
    expected = tuple(gan.get("expected_hw", []))
    if not expected:
        return {"status": "skipped", "reason": "no_expected_hw"}
    axes = variant.get("axes", {}) or {}
    crop_shape = tuple(variant.get("crop_shape", []) or [])
    if len(crop_shape) != 3:
        return {"status": "skipped", "reason": "crop_shape_missing"}
    si_axis = int(axes.get("si_axis", 0))
    ap_axis = int(axes.get("ap_axis", 1))
    slice_shape = (int(crop_shape[si_axis]), int(crop_shape[ap_axis]))
    if slice_shape != expected:
        name = variant.get("name", "unknown")
        raise ValueError(
            f"Dataset variant {name} has sagittal slice shape {slice_shape}, but GAN preset {preset_name} "
            f"expects {expected}. Use a compatible dataset variant or enable documented padding/resizing."
        )
    return {"status": "ok", "slice_shape": slice_shape, "expected_hw": expected}


def _contains_edit_me(value) -> bool:
    if isinstance(value, str):
        return "EDIT_ME" in value
    if isinstance(value, dict):
        return any(_contains_edit_me(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_edit_me(item) for item in value)
    return False


def _enabled_pseudo_sets(cfg: dict) -> list[dict]:
    return [item for item in cfg.get("pseudo_mask_sets", []) or [] if isinstance(item, dict) and item.get("enabled", True) is not False]


def validate_paper1_config(cfg: dict) -> list[dict]:
    rows = []
    strict = bool(cfg.get("project", {}).get("strict", False))
    enabled_features = set(cfg.get("features", {}).get("enabled", []) or [])
    pseudo_features_enabled = bool(enabled_features.intersection(PSEUDO_FEATURE_GROUPS))
    enabled_pseudo = _enabled_pseudo_sets(cfg)
    if pseudo_features_enabled and not enabled_pseudo:
        status = "failed" if strict else "warning"
        rows.append(
            {
                "check": "pseudo_features_require_pseudo_sets",
                "status": status,
                "reason": "Pseudo feature groups are enabled but no enabled pseudo_mask_sets are configured.",
            }
        )
        if strict:
            raise ValueError(rows[-1]["reason"])

    if _contains_edit_me(cfg):
        status = "failed" if strict else "warning"
        rows.append({"check": "edit_me_paths", "status": status, "reason": "Config contains EDIT_ME placeholders."})
        if strict:
            raise ValueError(rows[-1]["reason"])

    if not rows:
        rows.append({"check": "paper1_config", "status": "ok", "reason": ""})
    return rows


def validate_training_presets(cfg: dict) -> list[dict]:
    rows = validate_paper1_config(cfg)
    variants = {variant.get("name"): variant for variant in cfg.get("dataset_variants", []) or []}
    for preset_name, preset in (cfg.get("training_presets", {}) or {}).items():
        if not preset.get("enabled", False):
            continue
        variant = variants.get(preset.get("dataset_variant"))
        if variant is None:
            raise ValueError(f"Training preset {preset_name} references unknown dataset_variant {preset.get('dataset_variant')}")
        rows.append({"preset": preset_name, **validate_gan_crop_shape(variant, preset_name)})
    return rows
