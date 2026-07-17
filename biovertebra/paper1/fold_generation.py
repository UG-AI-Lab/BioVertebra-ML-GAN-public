from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


PIPELINE_MODES = ("NIR", "DTR", "CRR", "two_stage", "only_target", "target_first")
NIFTI_SUFFIXES = (".nii.gz", ".nii")


DEFAULT_FEATURE_GROUPS = {
    "real_height": [
        "real_volume",
        "real_bbox_si",
        "real_bbox_ap",
        "real_bbox_lr",
        "real_height_all",
        "real_height_anterior",
        "real_height_middle",
        "real_height_posterior",
        "real_height_min",
        "real_height_max",
        "real_height_ratio_min_max",
        "real_height_anterior_posterior_ratio",
        "real_height_middle_end_ratio",
        "vertebra_level",
        "region_thoracic",
        "region_lumbar",
    ],
    "central_rhlv": [
        "central_rhlv_all",
        "central_rhlv_anterior",
        "central_rhlv_middle",
        "central_rhlv_posterior",
        "central_rhlv_max",
        "central_height_loss_pct_max",
        "central_wedge_index",
        "central_biconcavity_index",
    ],
    "focal_rhlv": [
        "focal_rhlv_max",
        "focal_rhlv_p95",
        "focal_rhlv_top_mean",
        "focal_area_frac_20",
        "focal_area_frac_25",
        "focal_area_frac_40",
        "focal_support_columns",
    ],
    "endplate_rhlv": [
        "endplate_rhlv_anterior",
        "endplate_rhlv_middle",
        "endplate_rhlv_posterior",
        "endplate_rhlv_mean",
        "endplate_rhlv_max",
        "endplate_height_loss_pct_max",
        "endplate_wedge_index",
        "endplate_biconcavity_index",
        "real_endplate_reliable",
        "fake_endplate_reliable",
    ],
    "fused_counterfactual": [
        "real_height_all",
        "real_height_anterior",
        "real_height_middle",
        "real_height_posterior",
        "real_height_ratio_min_max",
        "vertebra_level",
        "region_thoracic",
        "region_lumbar",
        "central_rhlv_max",
        "focal_rhlv_max",
        "focal_rhlv_p95",
        "endplate_rhlv_mean",
        "endplate_rhlv_max",
        "pair_volume_deficit_pct",
        "pair_dice_3d",
    ],
    "legacy_rhlv_svm": [
        "legacy_pre_rhlv",
        "legacy_mid_rhlv",
        "legacy_post_rhlv",
        "legacy_focal_rhlv",
        "vertebra_level",
        "region_thoracic",
        "region_lumbar",
    ],
    "original_healthivert_rhlv_svm": [
        "original_pre_rhlv",
        "original_mid_rhlv",
        "original_post_rhlv",
        "vertebra_level",
        "region_thoracic",
        "region_lumbar",
    ],
    "real_height_plus_original_healthivert": [
        "real_volume",
        "real_bbox_si",
        "real_bbox_ap",
        "real_bbox_lr",
        "real_height_all",
        "real_height_anterior",
        "real_height_middle",
        "real_height_posterior",
        "real_height_min",
        "real_height_max",
        "real_height_ratio_min_max",
        "real_height_anterior_posterior_ratio",
        "real_height_middle_end_ratio",
        "vertebra_level",
        "region_thoracic",
        "region_lumbar",
        "original_pre_rhlv",
        "original_mid_rhlv",
        "original_post_rhlv",
    ],
    "original_noscale_rhlv_svm": [
        "original_healthivert_noscale_pre_rhlv",
        "original_healthivert_noscale_mid_rhlv",
        "original_healthivert_noscale_post_rhlv",
        "vertebra_level",
        "region_thoracic",
        "region_lumbar",
    ],
    "robust_lr_rhlv_svm": [
        "rhlv_ant_mean",
        "rhlv_mid_mean",
        "rhlv_post_mean",
        "rhlv_sag_max",
        "rhlv_sag_p95",
        "rhlv_sag_top20_mean",
        "loss_A1",
        "loss_A2",
        "loss_M",
        "loss_P1",
        "loss_P2",
        "lr_left_loss_mean",
        "lr_center_loss_mean",
        "lr_right_loss_mean",
        "lr_max_loss",
        "lr_asymmetry_index",
        "vertebra_level",
        "region_thoracic",
        "region_lumbar",
    ],
    "legacy_aux_rhlv_svm": [
        "legacy_pre_rhlv",
        "legacy_mid_rhlv",
        "legacy_post_rhlv",
        "lr_asymmetry_index",
        "negative_loss_fraction",
        "fake_component_count",
        "fake_largest_component_fraction",
        "real_greater_than_fake_fraction",
        "fake_core_width",
        "n_valid_columns",
        "vertebra_level",
        "region_thoracic",
        "region_lumbar",
    ],
    "shape_residual_svm": [
        "legacy_pre_rhlv",
        "legacy_mid_rhlv",
        "legacy_post_rhlv",
        "legacy_focal_rhlv",
        "shape_volume_ratio",
        "shape_height_ratio",
        "shape_dtw_area_dist",
        "shape_max_area_ratio",
    ],
    "optimized_rhlv_svm": [
        "optimized_pre_rhlv",
        "optimized_mid_rhlv",
        "optimized_post_rhlv",
        "optimized_focal_rhlv",
        "global_height_loss",
    ],
    "grid_ghl_svm": [
        "grid_ghl_pre",
        "grid_ghl_mid",
        "grid_ghl_post",
    ],
}


LEGACY_FEATURE_GROUP_CLASSIFIERS = {
    "legacy_rhlv_svm": ["linear_svm_balanced", "hist_gradient_boosting"],
    "original_healthivert_rhlv_svm": ["linear_svm_balanced"],
    "real_height_plus_original_healthivert": ["linear_svm_balanced"],
    "shape_residual_svm": ["linear_svm_balanced"],
    "optimized_rhlv_svm": ["linear_svm_balanced"],
    "grid_ghl_svm": ["linear_svm_balanced"],
    "original_noscale_rhlv_svm": ["linear_svm_balanced"],
    "robust_lr_rhlv_svm": ["linear_svm_balanced"],
    "legacy_aux_rhlv_svm": ["linear_svm_balanced", "logistic_regression_balanced", "hist_gradient_boosting"],
}


LEGACY_PAIRED_COMPARISONS = [
    {
        "name": "legacy_NIR_vs_DTR",
        "model_a": {
            "feature_family": "legacy_rhlv_svm",
            "classifier_name": "linear_svm_balanced",
            "pseudo_set": "gan_dtr",
        },
        "model_b": {
            "feature_family": "legacy_rhlv_svm",
            "classifier_name": "linear_svm_balanced",
            "pseudo_set": "gan_nir",
        },
        "metrics": ["qwk", "macro_f1", "balanced_accuracy", "mae", "fracture_ge2_f1"],
    },
    {
        "name": "legacy_NIR_vs_CRR",
        "model_a": {
            "feature_family": "legacy_rhlv_svm",
            "classifier_name": "linear_svm_balanced",
            "pseudo_set": "gan_nir",
        },
        "model_b": {
            "feature_family": "legacy_rhlv_svm",
            "classifier_name": "linear_svm_balanced",
            "pseudo_set": "gan_crr",
        },
        "metrics": ["qwk", "macro_f1", "balanced_accuracy", "mae", "fracture_ge2_f1"],
    },
]


PAPER_FEATURE_NAMES = (
    "real_height",
    "original_healthivert_rhlv_svm",
    "real_height_plus_original_healthivert",
    "optimized_rhlv_svm",
    "robust_lr_rhlv_svm",
    "legacy_aux_rhlv_svm",
)
PAPER_FEATURE_GROUPS = {name: DEFAULT_FEATURE_GROUPS[name] for name in PAPER_FEATURE_NAMES}
PAPER_FEATURE_GROUP_CLASSIFIERS = {name: ["linear_svm_balanced"] for name in PAPER_FEATURE_NAMES}
PAPER_PAIRED_COMPARISONS = [
    {
        "name": f"{name}_vs_real_height",
        "model_a": {
            "feature_family": name,
            "classifier_name": "linear_svm_balanced",
            "pseudo_set": "gan_DTR",
        },
        "model_b": {
            "feature_family": "real_height",
            "classifier_name": "linear_svm_balanced",
            "pseudo_set": "real_only",
        },
        "metrics": ["qwk", "sensitivity", "auprc"],
    }
    for name in PAPER_FEATURE_NAMES
    if name != "real_height"
]


@dataclass(frozen=True)
class FoldJob:
    fold: int
    split: str
    mode: str
    labels_json: Path
    model_dir: Path
    checkpoint_path: Path
    output_dir: Path
    diff_output_dir: Path | None
    case_ids: list[str]
    command: list[str]
    status: str
    reason: str = ""


@dataclass(frozen=True)
class GenerationPlan:
    settings: dict[str, Any]
    output_root: Path
    dataroot: Path
    data_root_source: str
    ct_dir: Path
    label_dir: Path
    dataroot_mismatches: list[dict[str, str]]
    jobs: list[FoldJob]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return payload


def _as_list(value: Any, *, default: list[str] | None = None) -> list[str]:
    if value is None:
        return list(default or [])
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def parse_modes(value: Any = "all") -> list[str]:
    requested = _as_list(value, default=["all"])
    if any(item.lower() == "all" for item in requested):
        return list(PIPELINE_MODES)
    invalid = [item for item in requested if item not in PIPELINE_MODES]
    if invalid:
        raise ValueError(f"Unsupported pipeline mode(s): {', '.join(invalid)}")
    return requested


def parse_splits(value: Any = None) -> list[str]:
    splits = [item.lower() for item in _as_list(value, default=["test"])]
    if not splits:
        raise ValueError("At least one split is required")
    return splits


def _fold_number(path: Path) -> int | None:
    name = path.name
    if name.startswith("fold_"):
        text = name.split("fold_", 1)[1]
    else:
        text = name
    try:
        return int(text)
    except ValueError:
        return None


def _discover_folds(fold_root: Path, label_json_name: str) -> list[int]:
    folds = []
    for item in sorted(fold_root.iterdir()):
        if not item.is_dir():
            continue
        fold = _fold_number(item)
        if fold is not None and (item / label_json_name).exists():
            folds.append(fold)
    if not folds:
        raise ValueError(f"No fold_N/{label_json_name} folders found under {fold_root}")
    return folds


def parse_folds(value: Any, fold_root: Path, label_json_name: str) -> list[int]:
    requested = _as_list(value, default=["all"])
    if any(item.lower() == "all" for item in requested):
        return _discover_folds(fold_root, label_json_name)
    folds = []
    for item in requested:
        text = item
        if text.startswith("fold_"):
            text = text.split("fold_", 1)[1]
        folds.append(int(text))
    return sorted(dict.fromkeys(folds))


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _resolve_path(value: str | Path | None, *, base: Path | None = None) -> Path | None:
    if value is None or str(value).strip() == "":
        return None
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return (base or _repo_root()) / path


def _load_run_config(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "run_config.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _models_container(models_root: Path) -> Path:
    nested = models_root / "MODELS"
    return nested if nested.exists() else models_root


def _resolve_model_dir(models_root: Path, base_name: str | None, fold: int) -> Path:
    container = _models_container(models_root)
    if base_name:
        return container / f"{base_name}_fold_{fold}"
    matches = sorted(path for path in container.glob(f"*_fold_{fold}") if path.is_dir())
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"No model directory ending in _fold_{fold} under {container}")
    names = ", ".join(path.name for path in matches[:10])
    raise ValueError(f"Multiple model directories match fold_{fold}; set base_name. Candidates: {names}")


def _resolve_checkpoint(model_dir: Path, checkpoint: str) -> Path:
    formatted = checkpoint.format(model_dir=str(model_dir), fold=model_dir.name.rsplit("_fold_", 1)[-1])
    path = Path(formatted).expanduser()
    if path.is_absolute():
        return path
    in_checkpoints = model_dir / "checkpoints" / path
    if in_checkpoints.exists() or not (model_dir / path).exists():
        return in_checkpoints
    return model_dir / path


def _load_labels(path: Path) -> dict[str, dict[str, int]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    out: dict[str, dict[str, int]] = {}
    for split, mapping in payload.items():
        if not isinstance(mapping, dict):
            continue
        out[str(split).lower()] = {str(case_id): int(grade) for case_id, grade in mapping.items()}
    return out


def _case_ids_for_split(labels: dict[str, dict[str, int]], split: str) -> list[str]:
    if split not in labels:
        raise ValueError(f"Split '{split}' not present in labels.json; available: {sorted(labels)}")
    return sorted(labels[split])


def _output_name_for_case(case_id: str, save_gz: bool) -> str:
    return f"{case_id}.nii.gz" if save_gz else f"{case_id}.nii"


def _find_output_file(folder: Path, case_id: str) -> Path | None:
    for suffix in NIFTI_SUFFIXES:
        path = folder / f"{case_id}{suffix}"
        if path.exists():
            return path
    return None


def _outputs_complete(job: FoldJob, save_gz: bool, write_diffs: bool) -> bool:
    for case_id in job.case_ids:
        expected = _output_name_for_case(case_id, save_gz)
        if not (job.output_dir / "CT_fake" / expected).exists():
            return False
        if not (job.output_dir / "label_fake" / expected).exists():
            return False
        if write_diffs and job.diff_output_dir is not None and not (job.diff_output_dir / expected).exists():
            return False
    return True


def _coverage_audit(plan: GenerationPlan) -> dict[str, Any]:
    """Audit selected split coverage.

    ``train,val,test`` is the fold-local GAN+SVM design: duplicate case IDs
    across folds are expected because each outer fold has its own GAN outputs.

    ``test`` across all folds is the optional out-of-fold feature design: each
    case should appear exactly once globally.
    """
    all_cases: dict[str, set[int]] = {}
    selected_occurrences: dict[str, list[str]] = {}
    seen_fold_splits: set[tuple[int, str]] = set()

    for job in plan.jobs:
        key = (int(job.fold), str(job.split))
        if key in seen_fold_splits:
            continue
        seen_fold_splits.add(key)

        labels = _load_labels(job.labels_json)
        for mapping in labels.values():
            for case_id in mapping:
                all_cases.setdefault(str(case_id), set()).add(int(job.fold))

        for case_id in job.case_ids:
            selected_occurrences.setdefault(str(case_id), []).append(f"fold_{job.fold}/{job.split}")

    missing = sorted(set(all_cases) - set(selected_occurrences))
    duplicate = sorted(case_id for case_id, occurrences in selected_occurrences.items() if len(occurrences) > 1)
    extra = sorted(set(selected_occurrences) - set(all_cases))
    selected_splits = sorted({job.split for job in plan.jobs})
    coverage_mode = "fold_local" if {"train", "val", "test"}.issubset(set(selected_splits)) else "out_of_fold"
    return {
        "coverage_mode": coverage_mode,
        "selected_splits": selected_splits,
        "n_all_cases": len(all_cases),
        "n_selected_unique_cases": len(selected_occurrences),
        "n_missing_cases": len(missing),
        "n_duplicate_selected_cases": len(duplicate),
        "n_extra_selected_cases": len(extra),
        "missing_cases": missing,
        "duplicate_selected_cases": {case_id: selected_occurrences[case_id] for case_id in duplicate},
        "extra_selected_cases": extra,
    }


def _coverage_rows(audit: dict[str, Any]) -> list[dict[str, Any]]:
    rows = [
        {
            "row_type": "summary",
            "coverage_mode": audit["coverage_mode"],
            "selected_splits": ",".join(audit["selected_splits"]),
            "n_all_cases": audit["n_all_cases"],
            "n_selected_unique_cases": audit["n_selected_unique_cases"],
            "n_missing_cases": audit["n_missing_cases"],
            "n_duplicate_selected_cases": audit["n_duplicate_selected_cases"],
            "n_extra_selected_cases": audit["n_extra_selected_cases"],
            "case_id": "",
            "occurrences": "",
        }
    ]
    for case_id in audit["missing_cases"]:
        rows.append({"row_type": "missing_case", "case_id": case_id, "occurrences": ""})
    if audit["coverage_mode"] == "out_of_fold":
        for case_id, occurrences in audit["duplicate_selected_cases"].items():
            rows.append({"row_type": "duplicate_selected_case", "case_id": case_id, "occurrences": ";".join(occurrences)})
    for case_id in audit["extra_selected_cases"]:
        rows.append({"row_type": "extra_selected_case", "case_id": case_id, "occurrences": ""})
    return rows


def _print_coverage_audit(audit: dict[str, Any]) -> None:
    if audit["coverage_mode"] == "fold_local":
        print(
            "Fold-local split coverage: "
            f"{audit['n_selected_unique_cases']}/{audit['n_all_cases']} unique cases covered; "
            f"cross-fold duplicate case IDs are expected."
        )
        if audit["n_missing_cases"]:
            print("Coverage warning: selected train/val/test splits are missing cases from the fold labels.")
        return

    print(
        "Out-of-fold split coverage: "
        f"{audit['n_selected_unique_cases']}/{audit['n_all_cases']} unique cases, "
        f"missing={audit['n_missing_cases']}, "
        f"duplicates={audit['n_duplicate_selected_cases']}"
    )
    if audit["n_missing_cases"] or audit["n_duplicate_selected_cases"]:
        print(
            "Coverage warning: selected splits do not form a complete one-output-per-case "
            "out-of-fold set. Real runs write generation_coverage.csv for inspection."
        )


def _merge_cli_settings(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    settings = dict(config.get("fold_generation", config) or {})
    overrides = {
        "fold_root": args.fold_root,
        "models_root": args.models_root,
        "base_name": args.base_name,
        "checkpoint": args.checkpoint,
        "dataroot": args.dataroot,
        "output_name": args.output_name,
        "folds": args.folds,
        "modes": args.modes,
        "splits": args.splits,
        "device": args.device,
        "ngf": args.ngf,
        "num_workers": args.num_workers,
        "batch_size": args.batch_size,
        "assembly_mode": args.assembly_mode,
        "continue_on_error": args.continue_on_error,
        "failure_policy": args.failure_policy,
        "save_gz": args.save_gz,
        "ignore_cam": args.ignore_cam,
        "write_diffs": args.write_diffs,
        "diff_mode": args.diff_mode,
    }
    for key, value in overrides.items():
        if value is not None:
            settings[key] = value
    if args.dataroot is not None:
        settings["_dataroot_source"] = "cli_override"
    return settings


def _command_for_job(
    *,
    settings: dict[str, Any],
    checkpoint_path: Path,
    ct_dir: Path,
    output_dir: Path,
    diff_output_dir: Path | None,
    labels_json: Path,
    split: str,
    mode: str,
) -> list[str]:
    eval_module = settings.get("eval_module", "biovertebra.evaluation.sagittal_eval")
    if eval_module:
        command = [
            str(settings.get("python", sys.executable)),
            "-m",
            eval_module,
        ]
    else:
        eval_script = Path(str(settings.get("eval_script", "eval_3d_sagittal_twostage_final.py")))
        if not eval_script.is_absolute():
            eval_script = _repo_root() / eval_script
        command = [
            str(settings.get("python", sys.executable)),
            str(eval_script),
        ]
    command.extend([
        "--model_path",
        str(checkpoint_path),
        "--input_ct",
        str(ct_dir),
        "--output_dir",
        str(output_dir),
        "--device",
        str(settings.get("device", "cuda:0")),
        "--ngf",
        str(int(settings.get("ngf", 32))),
        "--pipeline_mode",
        mode,
        "--failure_policy",
        str(settings.get("failure_policy", "previous_fake")),
        "--num_workers",
        str(int(settings.get("num_workers", 8))),
        "--batch_size",
        str(int(settings.get("batch_size", 100))),
        "--config",
        str(labels_json),
        "--include_splits",
        split,
        "--debug",
    ])
    if bool(settings.get("save_gz", True)):
        command.append("--save_gz")
    if bool(settings.get("ignore_cam", True)):
        command.append("--ignore_cam")
    if bool(settings.get("write_diffs", True)) and diff_output_dir is not None:
        command.extend(["--diff_output_dir", str(diff_output_dir), "--diff_mode", str(settings.get("diff_mode", "label_height"))])
    for item in settings.get("extra_eval_args", []) or []:
        command.append(str(item))
    return command


def build_generation_plan(settings: dict[str, Any]) -> GenerationPlan:
    fold_root = _resolve_path(settings.get("fold_root"))
    models_root = _resolve_path(settings.get("models_root"))
    if fold_root is None or models_root is None:
        raise ValueError("fold_root and models_root are required")
    label_json_name = str(settings.get("label_json_name", "labels.json"))
    folds = parse_folds(settings.get("folds", "all"), fold_root, label_json_name)
    splits = parse_splits(settings.get("splits", "test"))
    modes = parse_modes(settings.get("modes", "all"))
    output_root = models_root / str(settings.get("output_name", "GeneratedOutputs"))
    base_name = settings.get("base_name")
    checkpoint_name = str(settings.get("checkpoint", "2200_net_G.pth"))

    fold_models: dict[int, Path] = {}
    fold_run_configs: dict[int, dict[str, Any]] = {}
    dataroots = {}
    for fold in folds:
        model_dir = _resolve_model_dir(models_root, str(base_name) if base_name else None, fold)
        fold_models[fold] = model_dir
        run_config = _load_run_config(model_dir)
        fold_run_configs[fold] = run_config
        if run_config.get("dataroot"):
            dataroots[fold] = str(run_config["dataroot"])

    dataroot_override = _resolve_path(settings.get("dataroot"))
    dataroot_mismatches: list[dict[str, str]] = []
    if dataroot_override is not None:
        dataroot = dataroot_override
        data_root_source = str(settings.get("_dataroot_source", "config_override"))
        for fold, configured in dataroots.items():
            if Path(configured) != dataroot:
                dataroot_mismatches.append(
                    {"fold": f"fold_{fold}", "run_config_dataroot": configured, "selected_dataroot": str(dataroot)}
                )
    else:
        unique = sorted(set(dataroots.values()))
        if len(unique) != 1:
            detail = ", ".join(f"fold_{fold}={path}" for fold, path in sorted(dataroots.items()))
            raise ValueError(
                "Could not infer one shared dataroot from selected fold run_config.json files. "
                f"Found {len(unique)} unique values: {detail}. Pass --dataroot explicitly."
            )
        dataroot = Path(unique[0])
        data_root_source = "run_config"

    ct_dir = dataroot / "CT"
    label_dir = dataroot / "label"
    jobs: list[FoldJob] = []
    for fold in folds:
        labels_json = fold_root / f"fold_{fold}" / label_json_name
        labels = _load_labels(labels_json)
        model_dir = fold_models[fold]
        checkpoint_path = _resolve_checkpoint(model_dir, checkpoint_name)
        for split in splits:
            case_ids = _case_ids_for_split(labels, split)
            for mode in modes:
                output_dir = output_root / f"fold_{fold}" / split / mode
                diff_output_dir = output_dir / "difference_maps" if bool(settings.get("write_diffs", True)) else None
                status = "ready"
                reason = ""
                if not model_dir.exists():
                    status = "blocked_missing_model_dir"
                    reason = str(model_dir)
                elif not checkpoint_path.exists():
                    status = "blocked_missing_checkpoint"
                    reason = str(checkpoint_path)
                elif not ct_dir.exists():
                    status = "blocked_missing_ct_dir"
                    reason = str(ct_dir)
                elif not label_dir.exists():
                    status = "blocked_missing_label_dir"
                    reason = str(label_dir)
                command = _command_for_job(
                    settings=settings,
                    checkpoint_path=checkpoint_path,
                    ct_dir=ct_dir,
                    output_dir=output_dir,
                    diff_output_dir=diff_output_dir,
                    labels_json=labels_json,
                    split=split,
                    mode=mode,
                )
                jobs.append(
                    FoldJob(
                        fold=fold,
                        split=split,
                        mode=mode,
                        labels_json=labels_json,
                        model_dir=model_dir,
                        checkpoint_path=checkpoint_path,
                        output_dir=output_dir,
                        diff_output_dir=diff_output_dir,
                        case_ids=case_ids,
                        command=command,
                        status=status,
                        reason=reason,
                    )
                )

    return GenerationPlan(
        settings=settings,
        output_root=output_root,
        dataroot=dataroot,
        data_root_source=data_root_source,
        ct_dir=ct_dir,
        label_dir=label_dir,
        dataroot_mismatches=dataroot_mismatches,
        jobs=jobs,
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _job_row(job: FoldJob, *, save_gz: bool, write_diffs: bool) -> dict[str, Any]:
    return {
        "fold": job.fold,
        "split": job.split,
        "mode": job.mode,
        "status": job.status,
        "reason": job.reason,
        "n_cases": len(job.case_ids),
        "model_dir": str(job.model_dir),
        "checkpoint_path": str(job.checkpoint_path),
        "checkpoint_exists": job.checkpoint_path.exists(),
        "labels_json": str(job.labels_json),
        "output_dir": str(job.output_dir),
        "diff_output_dir": str(job.diff_output_dir or ""),
        "outputs_complete": _outputs_complete(job, save_gz=save_gz, write_diffs=write_diffs),
        "command": " ".join(job.command),
    }


def _write_plan_files(plan: GenerationPlan) -> None:
    settings = plan.settings
    save_gz = bool(settings.get("save_gz", True))
    write_diffs = bool(settings.get("write_diffs", True))
    plan.output_root.mkdir(parents=True, exist_ok=True)
    _write_json(
        plan.output_root / "run_manifest.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dataroot": str(plan.dataroot),
            "ct_dir": str(plan.ct_dir),
            "label_dir": str(plan.label_dir),
            "data_root_source": plan.data_root_source,
            "dataroot_mismatches": plan.dataroot_mismatches,
            "settings": settings,
        },
    )
    rows = [_job_row(job, save_gz=save_gz, write_diffs=write_diffs) for job in plan.jobs]
    _write_csv(plan.output_root / "generation_jobs.csv", rows)
    audit = _coverage_audit(plan)
    _write_json(plan.output_root / "generation_coverage.json", audit)
    _write_csv(plan.output_root / "generation_coverage.csv", _coverage_rows(audit))


def _write_job_status(job: FoldJob, payload: dict[str, Any]) -> None:
    _write_json(job.output_dir / "status.json", payload)


def _execute_job(job: FoldJob, *, force: bool, resume: bool, save_gz: bool, write_diffs: bool) -> dict[str, Any]:
    if job.status != "ready":
        payload = {"status": job.status, "reason": job.reason, "fold": job.fold, "split": job.split, "mode": job.mode}
        _write_job_status(job, payload)
        return payload
    if resume and not force and _outputs_complete(job, save_gz=save_gz, write_diffs=write_diffs):
        payload = {"status": "completed", "reused_completed": True, "fold": job.fold, "split": job.split, "mode": job.mode}
        _write_job_status(job, payload)
        return payload

    job.output_dir.mkdir(parents=True, exist_ok=True)
    (job.output_dir / "command.txt").write_text(" ".join(job.command) + "\n", encoding="utf-8")
    log_dir = job.output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    with (log_dir / "stdout.log").open("ab") as stdout, (log_dir / "stderr.log").open("ab") as stderr:
        result = subprocess.run(job.command, cwd=_repo_root(), stdout=stdout, stderr=stderr, check=False)
    completed = datetime.now(timezone.utc).isoformat()
    complete = _outputs_complete(job, save_gz=save_gz, write_diffs=write_diffs)
    status = "completed" if result.returncode == 0 and complete else "failed"
    payload = {
        "status": status,
        "return_code": int(result.returncode),
        "outputs_complete": bool(complete),
        "started_utc": started,
        "completed_utc": completed,
        "fold": job.fold,
        "split": job.split,
        "mode": job.mode,
        "n_cases": len(job.case_ids),
    }
    _write_job_status(job, payload)
    return payload


def _link_or_copy(source: Path, target: Path, mode: str, *, force: bool) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if not force:
            return "exists"
        target.unlink()
    if mode == "copy":
        shutil.copy2(source, target)
        return "copied"
    os.symlink(str(source), str(target))
    return "symlinked"


def _collect_grades_and_folds(plan: GenerationPlan, split: str) -> tuple[dict[str, int], list[dict[str, Any]]]:
    grades: dict[str, int] = {}
    folds: list[dict[str, Any]] = []
    seen_fold_cases: set[tuple[int, str]] = set()
    for job in plan.jobs:
        if job.split != split:
            continue
        labels = _load_labels(job.labels_json)
        for case_id, grade in labels[split].items():
            key = (int(job.fold), str(case_id))
            if key in seen_fold_cases:
                continue
            seen_fold_cases.add(key)
            if case_id in grades and grades[case_id] != grade:
                raise ValueError(f"Conflicting grades for {case_id}: {grades[case_id]} vs {grade}")
            grades[case_id] = int(grade)
            folds.append({"case_id": case_id, "fold": int(job.fold)})
    return grades, sorted(folds, key=lambda item: (item["fold"], item["case_id"]))


def _paper1_config(
    plan: GenerationPlan,
    split: str,
    grades_json: Path,
    folds_json: Path,
    pseudo_sets: list[dict[str, Any]],
    *,
    protocol: str = "predefined_cv5",
    output_root: Path | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    settings = plan.settings
    crop_shape = settings.get("crop_shape", [256, 256, 64])
    resolved_dataset_name = str(dataset_name or settings.get("dataset_variant", f"generated_{split}"))
    resolved_output_root = output_root or (plan.output_root / "Paper1Runs" / split)
    if protocol == "holdout_trainval_test":
        evaluation = {
            "protocols": ["holdout_trainval_test", "direct_binary_ge2"],
            "primary_protocol": "holdout_trainval_test",
            "primary_classifier": "linear_svm_balanced",
            "primary_metric": "qwk",
            "bootstrap_samples": 0,
            "holdout": {"train_splits": ["train", "val"], "test_splits": ["test"]},
            "feature_groups": PAPER_FEATURE_GROUPS,
            "feature_group_classifiers": PAPER_FEATURE_GROUP_CLASSIFIERS,
            "paired_comparisons": PAPER_PAIRED_COMPARISONS,
        }
    else:
        evaluation = {
            "protocols": ["predefined_cv5", "direct_binary_ge2"],
            "primary_protocol": "predefined_cv5",
            "cv_splits": 5,
            "predefined_fold_key": "all",
            "primary_classifier": "linear_svm_balanced",
            "primary_metric": "qwk",
            "bootstrap_samples": 1000,
            "feature_groups": PAPER_FEATURE_GROUPS,
            "feature_group_classifiers": PAPER_FEATURE_GROUP_CLASSIFIERS,
            "paired_comparisons": PAPER_PAIRED_COMPARISONS,
        }
    return {
        "repo_root": str(_repo_root()),
        "project": {
            "name": str(settings.get("paper1_project_name", "paper1_fold_generated_gan")),
            "seed": int(settings.get("seed", 42)),
            "output_root": str(resolved_output_root),
            "strict": True,
        },
        "paths": {
            "grade_json": str(grades_json),
            "real_mask_dir": str(plan.label_dir),
            "ct_dir": str(plan.ct_dir),
            "predefined_folds": {"all": str(folds_json), "thoracic": str(folds_json), "lumbar": str(folds_json)},
        },
        "dataset_variants": [
            {
                "name": resolved_dataset_name,
                "enabled": True,
                "role": "primary",
                "ct_dir": str(plan.ct_dir),
                "label_dir": str(plan.label_dir),
                "grade_json": str(grades_json),
                "crop_shape": crop_shape,
                "axes": {"si_axis": 0, "si_direction": "inferior_to_superior", "ap_axis": 1, "ap_direction": "anterior_to_posterior", "lr_axis": 2, "lr_direction": "left_to_right"},
                "affine_policy": "identity_ignore",
                "spacing": {"source": "config", "values": [1.0, 1.0, 1.0], "units": "voxel"},
                "gan_2d_input": {"slice_axis": 2, "image_axes": [0, 1], "expected_hw": [256, 256], "incompatible_action": "fail_with_clear_message"},
            }
        ],
        "mask_policy": {
            "real_target_mode": "target_id_from_case_id",
            "fake_target_mode": "target_id_from_case_id",
            "fake_target_allowed_modes": ["target_id_from_case_id"],
            "largest_component_fallback_warn": True,
            "never_use_all_nonzero_as_target": True,
        },
        "pseudo_mask_sets": pseudo_sets,
        "external_predictions": [],
        "features": {
            "enabled": ["real_height", "central_rhlv", "focal_rhlv", "endplate_rhlv", "fused_counterfactual", "legacy_rhlv_svm", "original_healthivert_rhlv_svm", "shape_residual_svm", "optimized_rhlv_svm", "grid_ghl_svm", "real_height_plus_original_healthivert"],
            "rhlv": {"si_axis": 0, "ap_axis": 1, "lr_axis": 2},
            "endplate": {"si_axis": 0, "ap_axis": 1, "lr_axis": 2},
        },
        "runtime": {"num_workers": int(settings.get("feature_workers", 4)), "chunk_size": 16, "write_case_cache": True, "fail_fast": False},
        "training": {"enabled": False, "mode": "reuse_existing_fold_models"},
        "inference": {"enabled": False, "include_generated_pseudo_mask_sets": False},
        "evaluation": evaluation,
        "reporting": {"make_plots": True, "max_case_studies": 40, "make_markdown_summary": True},
        "profiles": {"fast": {}, "final": {"evaluation": {"bootstrap_samples": 1000}}},
    }


def assemble_out_of_fold_paper1_inputs(plan: GenerationPlan, *, force: bool = False) -> list[dict[str, Any]]:
    """Assemble the optional out-of-fold pseudo-feature experiment.

    Only each fold's ``test`` outputs are merged.  This produces one pseudo mask
    per case when fold test partitions cover the full dataset exactly once.
    """
    settings = plan.settings
    assembly_mode = str(settings.get("assembly_mode", "symlink"))
    if assembly_mode not in {"symlink", "copy"}:
        raise ValueError("--assembly-mode must be symlink or copy")
    save_gz = bool(settings.get("save_gz", True))
    rows = []
    modes = sorted({job.mode for job in plan.jobs}, key=lambda item: PIPELINE_MODES.index(item))
    test_jobs = [job for job in plan.jobs if job.split == "test"]
    if not test_jobs:
        _write_csv(plan.output_root / "out_of_fold_case_output.csv", rows)
        return rows

    pseudo_sets = []
    for mode in modes:
        mode_root = plan.output_root / "Paper1OutOfFold" / mode
        merged_label_dir = mode_root / "label_fake"
        merged_ct_dir = mode_root / "CT_fake"
        pseudo_sets.append(
            {
                "name": f"gan_{mode}",
                "method_family": "gan",
                "path": str(merged_label_dir),
                "enabled": True,
                "fake_target_policy": "target_id_from_case_id",
            }
        )
        for job in test_jobs:
            if job.mode != mode:
                continue
            for case_id in job.case_ids:
                expected = _output_name_for_case(case_id, save_gz)
                source_label = _find_output_file(job.output_dir / "label_fake", case_id)
                target_label = merged_label_dir / expected
                label_status = "missing_source"
                if source_label is not None:
                    label_status = _link_or_copy(source_label, target_label, assembly_mode, force=force)

                source_ct = _find_output_file(job.output_dir / "CT_fake", case_id)
                target_ct = merged_ct_dir / expected
                ct_status = "missing_source"
                if source_ct is not None:
                    ct_status = _link_or_copy(source_ct, target_ct, assembly_mode, force=force)

                rows.append(
                    {
                        "experiment": "out_of_fold",
                        "split": job.split,
                        "mode": mode,
                        "case_id": case_id,
                        "fold": job.fold,
                        "source_label_fake": str(source_label or ""),
                        "paper1_label_fake": str(target_label),
                        "source_ct_fake": str(source_ct or ""),
                        "paper1_ct_fake": str(target_ct),
                        "assembly_mode": assembly_mode,
                        "label_status": label_status,
                        "ct_status": ct_status,
                    }
                )

    config_dir = plan.output_root / "Paper1OutOfFoldConfig"
    grades, folds = _collect_grades_and_folds(plan, "test")
    grades_json = config_dir / "grades.json"
    folds_json = config_dir / "predefined_folds.json"
    _write_json(grades_json, {"all": grades})
    _write_json(folds_json, folds)
    _write_json(
        config_dir / "source_manifest.json",
        {
            "dataroot": str(plan.dataroot),
            "ct_dir": str(plan.ct_dir),
            "label_dir": str(plan.label_dir),
            "splits": ["test"],
            "evaluation_design": "out_of_fold_test_only_predefined_cv5",
        },
    )
    with (config_dir / "pseudo_mask_sets.generated.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"pseudo_mask_sets": pseudo_sets}, handle, sort_keys=False)
    with (config_dir / "paper1_out_of_fold.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            _paper1_config(
                plan,
                "out_of_fold",
                grades_json,
                folds_json,
                pseudo_sets,
                protocol="predefined_cv5",
                output_root=plan.output_root / "Paper1OutOfFoldRuns",
                dataset_name=f"{settings.get('dataset_variant', 'generated')}_out_of_fold",
            ),
            handle,
            sort_keys=False,
        )

    _write_csv(plan.output_root / "out_of_fold_case_output.csv", rows)
    return rows


def assemble_paper1_inputs(plan: GenerationPlan, *, force: bool = False) -> list[dict[str, Any]]:
    """Backward-compatible alias for the out-of-fold Paper1 assembly."""
    return assemble_out_of_fold_paper1_inputs(plan, force=force)


def assemble_fold_local_paper1_inputs(plan: GenerationPlan, *, force: bool = False) -> list[dict[str, Any]]:
    """Assemble one fold-local Paper1 holdout config per GAN fold.

    This is the main design for evaluating the full GAN+RHLV+SVM pipeline:
    each fold's GAN outputs are used for that same fold's train/val/test rows,
    then the SVM trains on train+val and evaluates on test.
    """
    settings = plan.settings
    assembly_mode = str(settings.get("assembly_mode", "symlink"))
    if assembly_mode not in {"symlink", "copy"}:
        raise ValueError("--assembly-mode must be symlink or copy")
    save_gz = bool(settings.get("save_gz", True))
    modes = sorted({job.mode for job in plan.jobs}, key=lambda item: PIPELINE_MODES.index(item))
    folds = sorted({int(job.fold) for job in plan.jobs})
    rows = []

    for fold in folds:
        fold_jobs = [job for job in plan.jobs if int(job.fold) == fold]
        if not fold_jobs:
            continue
        labels = _load_labels(fold_jobs[0].labels_json)
        selected_splits = [split for split in ("train", "val", "test") if any(job.split == split for job in fold_jobs)]
        if "test" not in selected_splits or "train" not in selected_splits:
            continue

        pseudo_sets = []
        for mode in modes:
            mode_root = plan.output_root / f"fold_{fold}" / "all_splits" / mode
            merged_label_dir = mode_root / "label_fake"
            merged_ct_dir = mode_root / "CT_fake"
            pseudo_sets.append(
                {
                    "name": f"gan_{mode}",
                    "method_family": "gan",
                    "path": str(merged_label_dir),
                    "enabled": True,
                    "fake_target_policy": "target_id_from_case_id",
                }
            )
            for job in fold_jobs:
                if job.mode != mode:
                    continue
                for case_id in job.case_ids:
                    expected = _output_name_for_case(case_id, save_gz)
                    source_label = _find_output_file(job.output_dir / "label_fake", case_id)
                    target_label = merged_label_dir / expected
                    label_status = "missing_source"
                    if source_label is not None:
                        label_status = _link_or_copy(source_label, target_label, assembly_mode, force=force)

                    source_ct = _find_output_file(job.output_dir / "CT_fake", case_id)
                    target_ct = merged_ct_dir / expected
                    ct_status = "missing_source"
                    if source_ct is not None:
                        ct_status = _link_or_copy(source_ct, target_ct, assembly_mode, force=force)
                    rows.append(
                        {
                            "experiment": "fold_local",
                            "fold": fold,
                            "split": job.split,
                            "mode": mode,
                            "case_id": case_id,
                            "source_label_fake": str(source_label or ""),
                            "paper1_label_fake": str(target_label),
                            "source_ct_fake": str(source_ct or ""),
                            "paper1_ct_fake": str(target_ct),
                            "assembly_mode": assembly_mode,
                            "label_status": label_status,
                            "ct_status": ct_status,
                        }
                    )

        config_dir = plan.output_root / "Paper1FoldLocalConfig" / f"fold_{fold}"
        grade_payload = {split: labels.get(split, {}) for split in selected_splits}
        fold_rows = [
            {"case_id": case_id, "fold": fold}
            for split in selected_splits
            for case_id in sorted(labels.get(split, {}))
        ]
        grades_json = config_dir / "grades.json"
        folds_json = config_dir / "predefined_folds.json"
        _write_json(grades_json, grade_payload)
        _write_json(folds_json, fold_rows)
        _write_json(
            config_dir / "source_manifest.json",
            {
                "dataroot": str(plan.dataroot),
                "ct_dir": str(plan.ct_dir),
                "label_dir": str(plan.label_dir),
                "fold": fold,
                "splits": selected_splits,
                "evaluation_design": "fold_local_gan_trainval_svm_test",
            },
        )
        with (config_dir / "pseudo_mask_sets.generated.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump({"pseudo_mask_sets": pseudo_sets}, handle, sort_keys=False)
        with (config_dir / f"paper1_fold_{fold}.yaml").open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                _paper1_config(
                    plan,
                    f"fold_{fold}",
                    grades_json,
                    folds_json,
                    pseudo_sets,
                    protocol="holdout_trainval_test",
                    output_root=plan.output_root / "Paper1FoldLocalRuns" / f"fold_{fold}",
                    dataset_name=f"{settings.get('dataset_variant', 'generated')}_fold_{fold}",
                ),
                handle,
                sort_keys=False,
            )

    _write_csv(plan.output_root / "fold_local_case_output.csv", rows)
    return rows


def _summarize_results(plan: GenerationPlan, job_results: list[dict[str, Any]]) -> None:
    save_gz = bool(plan.settings.get("save_gz", True))
    write_diffs = bool(plan.settings.get("write_diffs", True))
    rows = []
    result_by_key = {(item.get("fold"), item.get("split"), item.get("mode")): item for item in job_results}
    for job in plan.jobs:
        result = result_by_key.get((job.fold, job.split, job.mode), {})
        row = _job_row(job, save_gz=save_gz, write_diffs=write_diffs)
        row["run_status"] = result.get("status", job.status)
        row["return_code"] = result.get("return_code", "")
        rows.append(row)
    _write_csv(plan.output_root / "generation_summary.csv", rows)


def run_generation(plan: GenerationPlan, *, dry_run: bool, resume: bool, force: bool) -> dict[str, Any]:
    print(f"Fold generation output: {plan.output_root}")
    print(f"Using dataroot: {plan.dataroot} ({plan.data_root_source})")
    print(f"Using CT dir: {plan.ct_dir}")
    print(f"Using label dir: {plan.label_dir}")
    if plan.dataroot_mismatches:
        print(f"Data root override differs from {len(plan.dataroot_mismatches)} fold run_config.json file(s).")
    coverage = _coverage_audit(plan)
    _print_coverage_audit(coverage)

    save_gz = bool(plan.settings.get("save_gz", True))
    write_diffs = bool(plan.settings.get("write_diffs", True))
    continue_on_error = bool(plan.settings.get("continue_on_error", False))

    if dry_run:
        for job in plan.jobs:
            row = _job_row(job, save_gz=save_gz, write_diffs=write_diffs)
            print(f"[dry-run] fold_{job.fold} {job.split} {job.mode}: {row['status']} cases={row['n_cases']}")
            print("  " + row["command"])
        return {"status": "dry_run", "n_jobs": len(plan.jobs)}

    _write_plan_files(plan)
    results = []
    for job in plan.jobs:
        result = _execute_job(job, force=force, resume=resume, save_gz=save_gz, write_diffs=write_diffs)
        results.append(result)
        print(f"fold_{job.fold} {job.split} {job.mode}: {result.get('status')}")
        if result.get("status") not in {"completed", "disabled"} and not continue_on_error:
            _summarize_results(plan, results)
            raise RuntimeError(f"Generation failed for fold_{job.fold} {job.split} {job.mode}: {result}")

    out_of_fold_rows = assemble_out_of_fold_paper1_inputs(plan, force=force)
    fold_local_rows = assemble_fold_local_paper1_inputs(plan, force=force)
    _summarize_results(plan, results)
    _write_json(
        plan.output_root / "completed_manifest.json",
        {
            "status": "completed",
            "n_jobs": len(results),
            "n_out_of_fold_rows": len(out_of_fold_rows),
            "n_fold_local_rows": len(fold_local_rows),
        },
    )
    return {
        "status": "completed",
        "n_jobs": len(results),
        "n_out_of_fold_rows": len(out_of_fold_rows),
        "n_fold_local_rows": len(fold_local_rows),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate fold-contained GAN pseudo-healthy outputs for Paper1.")
    parser.add_argument("--config", required=True, help="Path to fold-generation YAML config.")
    parser.add_argument("--fold-root", default=None, help="Root containing fold_N/labels.json folders.")
    parser.add_argument("--models-root", default=None, help="Root containing MODELS/<base>_fold_N folders.")
    parser.add_argument("--base-name", default=None, help="Model base name before _fold_N.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint filename/path, default from config or 2200_net_G.pth.")
    parser.add_argument("--dataroot", default=None, help="Dataset root with CT/ and label/. Overrides run_config.json dataroot.")
    parser.add_argument("--output-name", default=None, help="Output folder name under models root. Default: GeneratedOutputs.")
    parser.add_argument("--folds", default=None, help="all, a single fold number, or comma list such as 0,2,4.")
    parser.add_argument("--modes", default=None, help="all or comma list from two_stage,only_target,target_first.")
    parser.add_argument("--splits", default=None, help="Comma list of label splits to generate. Default: test.")
    parser.add_argument("--device", default=None, help="Torch device for evaluator.")
    parser.add_argument("--ngf", type=int, default=None, help="Generator ngf.")
    parser.add_argument("--num-workers", type=int, default=None, help="Evaluator save workers.")
    parser.add_argument("--batch-size", type=int, default=None, help="Evaluator model-forward batch size.")
    parser.add_argument("--assembly-mode", choices=["symlink", "copy"], default=None, help="How to assemble Paper1Pseudo folders.")
    parser.add_argument("--failure-policy", choices=["strict", "previous_fake"], default=None, help="Evaluator failed-slice policy.")
    parser.add_argument("--diff-mode", choices=["label_height", "ct_signed", "ct_abs"], default=None, help="Difference-map content.")
    parser.add_argument("--continue-on-error", action="store_true", default=None, help="Continue to later jobs after a failed job.")
    parser.add_argument("--save-gz", action=argparse.BooleanOptionalAction, default=None, help="Write evaluator outputs as .nii.gz.")
    parser.add_argument("--ignore-cam", action=argparse.BooleanOptionalAction, default=None, help="Pass --ignore_cam to evaluator.")
    parser.add_argument("--write-diffs", action=argparse.BooleanOptionalAction, default=None, help="Write difference_maps for each mode.")
    parser.add_argument("--resume", action="store_true", help="Skip completed fold/split/mode outputs.")
    parser.add_argument("--force", action="store_true", help="Run jobs and rebuild assembled outputs even if outputs exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without writing outputs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    config = _read_yaml(config_path)
    settings = _merge_cli_settings(config, args)
    settings.setdefault("config_path", str(config_path))
    settings.setdefault("save_gz", True)
    settings.setdefault("failure_policy", "previous_fake")
    settings.setdefault("ignore_cam", True)
    settings.setdefault("write_diffs", True)
    settings.setdefault("diff_mode", "label_height")
    settings.setdefault("num_workers", 8)
    settings.setdefault("batch_size", 100)
    settings.setdefault("assembly_mode", "symlink")
    settings.setdefault("checkpoint", "2200_net_G.pth")
    plan = build_generation_plan(settings)
    run_generation(plan, dry_run=bool(args.dry_run), resume=bool(args.resume), force=bool(args.force))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
