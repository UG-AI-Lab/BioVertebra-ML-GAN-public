from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


CORE_REQUIRED_FILES = [
    "00_audit/case_manifest.csv",
    "00_audit/fold_grade_distribution.csv",
    "00_audit/region_grade_distribution.csv",
    "00_audit/method_coverage.csv",
    "00_audit/target_id_audit.csv",
    "00_audit/shape_audit.csv",
    "03_features/measurements.csv",
    "03_features/measurement_status.csv",
    "03_features/feature_missingness.csv",
    "summary.md",
]

PAPER_TABLES = [
    "06_tables/table1_dataset_summary.csv",
    "06_tables/table2_real_only_baselines.csv",
    "06_tables/supplementary_all_metrics.csv",
]

PAPER_PROTOCOL_OUTPUTS = [
    "04_evaluation/predictions_{protocol}.csv",
    "04_evaluation/metrics_{protocol}.csv",
    "04_evaluation/metrics_by_region_{protocol}.csv",
    "04_evaluation/metrics_by_grade_{protocol}.csv",
    "04_evaluation/metrics_by_task_{protocol}.csv",
]

PSEUDO_PAPER_OUTPUTS = [
    "06_tables/table3_pseudohealthy_value.csv",
    "04_evaluation/paired_comparisons_{protocol}.csv",
]


def _csv_nonempty(path: Path) -> bool:
    try:
        return path.exists() and len(pd.read_csv(path)) > 0
    except Exception:
        return False


def _file_nonempty(path: Path) -> bool:
    if path.suffix == ".csv":
        return _csv_nonempty(path)
    try:
        return path.exists() and path.stat().st_size > 0
    except OSError:
        return False


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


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


def _enabled_pseudo_sets(cfg: dict[str, Any]) -> list[str]:
    sets = []
    for item in cfg.get("pseudo_mask_sets", []) or []:
        if isinstance(item, dict) and item.get("enabled", True) is not False:
            name = item.get("name") or item.get("method_name")
            if name:
                sets.append(str(name))
    return sets


def _protocols(cfg: dict[str, Any], root: Path) -> list[str]:
    configured = (cfg.get("evaluation", {}) or {}).get("protocols") or []
    protocols = [str(item) for item in configured if item]
    if protocols:
        return protocols
    discovered = []
    for path in sorted((root / "04_evaluation").glob("predictions_*.csv")):
        discovered.append(path.stem.removeprefix("predictions_"))
    return discovered or ["predefined_cv5"]


def _threshold(cfg: dict[str, Any], names: list[str], default: float) -> float:
    validation = cfg.get("validation", {}) or {}
    for name in names:
        if name in validation:
            return float(validation[name])
    return default


def _add_check(checks: list[dict[str, Any]], root: Path, rel: str, *, required: bool) -> None:
    path = root / rel
    checks.append(
        {
            "file": rel,
            "required": bool(required),
            "exists": path.exists(),
            "nonempty": _file_nonempty(path),
        }
    )


def _failures_from_checks(checks: list[dict[str, Any]]) -> list[dict[str, str]]:
    failures = []
    for item in checks:
        if not item["required"]:
            continue
        if not item["exists"]:
            failures.append({"code": "missing_required_output", "file": item["file"], "message": f"Missing required output: {item['file']}"})
        elif not item["nonempty"]:
            failures.append({"code": "empty_required_output", "file": item["file"], "message": f"Required output is empty: {item['file']}"})
    return failures


def _measurement_rates(root: Path) -> tuple[float | None, float | None, pd.DataFrame]:
    status = _read_csv(root / "03_features" / "measurement_status.csv")
    if status.empty:
        return None, None, status
    reason = status.get("reason", pd.Series("", index=status.index)).astype(str)
    error_rate = float(status["status"].astype(str).str.contains("error|missing|empty", case=False, regex=True).mean()) if "status" in status.columns else None
    fallback_reason = reason.str.contains("largest_component", case=False, regex=False)
    fallback_policy = (
        status.get("fake_target_policy_used", pd.Series("", index=status.index)).astype(str).eq("largest_component_nonzero")
        if "fake_target_policy_used" in status.columns
        else pd.Series(False, index=status.index)
    )
    fallback_rate = float((fallback_reason | fallback_policy).mean())
    return error_rate, fallback_rate, status


def _training_failures(root: Path, cfg: dict[str, Any]) -> list[dict[str, str]]:
    training_cfg = cfg.get("training", {}) or {}
    if not bool(training_cfg.get("enabled", False)):
        return []
    jobs = _read_csv(root / "01_training" / "jobs.csv")
    if jobs.empty:
        return [{"code": "training_jobs_missing", "file": "01_training/jobs.csv", "message": "Training is enabled but jobs.csv is missing or empty."}]
    if "job_status" not in jobs.columns:
        return [{"code": "training_jobs_missing_status", "file": "01_training/jobs.csv", "message": "Training jobs are missing job_status."}]
    status = jobs["job_status"].astype(str)
    checkpoint_ok = jobs.get("checkpoint_exists", pd.Series(True, index=jobs.index)).astype(str).str.lower().isin(["true", "1", "yes"])
    incomplete = jobs[~(status.eq("completed") & checkpoint_ok)]
    if incomplete.empty:
        return []
    bad_statuses = ", ".join(sorted(incomplete["job_status"].astype(str).unique()))
    return [
        {
            "code": "training_jobs_incomplete",
            "file": "01_training/jobs.csv",
            "message": f"Training is enabled but jobs are not completed with checkpoints: {bad_statuses}",
        }
    ]


def _pseudo_failures(root: Path, protocols: list[str], pseudo_sets: list[str], measurement_status: pd.DataFrame) -> list[dict[str, str]]:
    failures = []
    if measurement_status.empty or "pseudo_set" not in measurement_status.columns or "status" not in measurement_status.columns:
        failures.append(
            {
                "code": "pseudo_status_missing",
                "file": "03_features/measurement_status.csv",
                "message": "Pseudo sets are enabled but measurement status cannot verify valid pseudo cases.",
            }
        )
    else:
        status = measurement_status["status"].astype(str)
        pseudo = measurement_status["pseudo_set"].astype(str)
        for pseudo_set in pseudo_sets:
            valid_cases = measurement_status[pseudo.eq(pseudo_set) & status.eq("ok")]
            if valid_cases.empty:
                failures.append(
                    {
                        "code": "pseudo_set_zero_valid_cases",
                        "file": "03_features/measurement_status.csv",
                        "message": f"Enabled pseudo set has zero valid cases: {pseudo_set}",
                    }
                )

    for protocol in protocols:
        paired_path = root / "04_evaluation" / f"paired_comparisons_{protocol}.csv"
        paired = _read_csv(paired_path)
        if paired.empty:
            continue
        if "status" not in paired.columns or paired["status"].astype(str).eq("skipped").all():
            failures.append(
                {
                    "code": "paired_comparisons_all_skipped",
                    "file": f"04_evaluation/paired_comparisons_{protocol}.csv",
                    "message": f"Paired comparisons are all skipped for protocol: {protocol}",
                }
            )
    return failures


def validate_output_dir(output_root: str | Path, *, mode: str = "smoke") -> dict:
    if mode not in {"smoke", "paper"}:
        raise ValueError(f"Unsupported validation mode: {mode}")

    root = Path(output_root)
    cfg = _read_config(root)
    protocols = _protocols(cfg, root)
    pseudo_sets = _enabled_pseudo_sets(cfg)
    pseudo_enabled = bool(pseudo_sets)
    checks: list[dict[str, Any]] = []

    for rel in CORE_REQUIRED_FILES:
        _add_check(checks, root, rel, required=True)
    for protocol in protocols:
        _add_check(checks, root, f"04_evaluation/predictions_{protocol}.csv", required=True)
        _add_check(checks, root, f"04_evaluation/metrics_{protocol}.csv", required=True)

    if mode == "paper":
        for rel in PAPER_TABLES:
            _add_check(checks, root, rel, required=True)
        for protocol in protocols:
            for template in PAPER_PROTOCOL_OUTPUTS:
                _add_check(checks, root, template.format(protocol=protocol), required=True)
            if pseudo_enabled:
                for template in PSEUDO_PAPER_OUTPUTS:
                    _add_check(checks, root, template.format(protocol=protocol), required=True)
    else:
        # Keep optional paper tables visible in smoke reports without failing smoke runs.
        for rel in [
            "06_tables/table1_dataset_summary.csv",
            "06_tables/table2_real_only_baselines.csv",
            "06_tables/table3_pseudohealthy_value.csv",
            "06_tables/table4_gan_ablation.csv",
            "06_tables/supplementary_all_metrics.csv",
        ]:
            _add_check(checks, root, rel, required=False)

    failures = _failures_from_checks(checks)
    measurement_error_rate, fallback_rate, measurement_status = _measurement_rates(root)
    threshold_default = 0.0 if mode == "paper" else 1.0
    max_measurement_error = _threshold(cfg, ["max_measurement_error_rate", "measurement_error_rate_max"], threshold_default)
    max_fallback = _threshold(
        cfg,
        ["max_largest_component_fallback_rate", "largest_component_fallback_rate_max", "pseudo_mask_fallback_rate_max"],
        threshold_default,
    )

    if measurement_error_rate is not None and measurement_error_rate > max_measurement_error:
        failures.append(
            {
                "code": "measurement_error_rate_exceeded",
                "file": "03_features/measurement_status.csv",
                "message": f"measurement_error_rate={measurement_error_rate:.4f} exceeds threshold {max_measurement_error:.4f}",
            }
        )
    if fallback_rate is not None and fallback_rate > max_fallback:
        failures.append(
            {
                "code": "largest_component_fallback_rate_exceeded",
                "file": "03_features/measurement_status.csv",
                "message": f"largest_component_fallback_rate={fallback_rate:.4f} exceeds threshold {max_fallback:.4f}",
            }
        )

    if mode == "paper":
        failures.extend(_training_failures(root, cfg))
        if pseudo_enabled:
            failures.extend(_pseudo_failures(root, protocols, pseudo_sets, measurement_status))

    report = {
        "status": "passed" if not failures else "failed",
        "mode": mode,
        "output_root": str(root),
        "checks": checks,
        "failures": failures,
        "measurement_error_rate": measurement_error_rate,
        "measurement_error_rate_threshold": max_measurement_error,
        "largest_component_fallback_rate": fallback_rate,
        "largest_component_fallback_rate_threshold": max_fallback,
        "pseudo_mask_sets_enabled": pseudo_sets,
        "protocols": protocols,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = ["# Validation Report", "", f"Status: {report['status']}", f"Mode: {mode}", ""]
    if failures:
        lines.extend(["## Failures", ""])
        for failure in failures:
            lines.append(f"- {failure['code']}: {failure['message']}")
        lines.append("")
    lines.extend(["## Checks", ""])
    for item in checks:
        lines.append(f"- {item['file']}: required={item['required']}, exists={item['exists']}, nonempty={item['nonempty']}")
    if measurement_error_rate is not None:
        lines.append(f"- measurement_error_rate: {measurement_error_rate:.4f} (threshold {max_measurement_error:.4f})")
    if fallback_rate is not None:
        lines.append(f"- largest_component_fallback_rate: {fallback_rate:.4f} (threshold {max_fallback:.4f})")
    (root / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Paper 1 output directory.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["smoke", "paper"], default="smoke")
    args = parser.parse_args(argv)
    report = validate_output_dir(args.output, mode=args.mode)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
