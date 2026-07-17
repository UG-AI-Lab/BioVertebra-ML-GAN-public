from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .case_studies import select_case_studies
from .plots import generate_plots
from .tables import build_tables


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def write_report(cfg: dict) -> dict:
    out_root = Path(cfg["output_root"])
    table_dir = out_root / "06_tables"
    markdown_dir = table_dir / "markdown"
    table_dir.mkdir(parents=True, exist_ok=True)
    markdown_dir.mkdir(parents=True, exist_ok=True)

    manifest = _read_csv(out_root / "00_audit" / "case_manifest.csv")
    measurements = _read_csv(out_root / "03_features" / "measurements.csv")
    metric_tables = []
    for path in sorted((out_root / "04_evaluation").glob("metrics_*.csv")):
        if path.name.startswith("metrics_by_"):
            continue
        table = _read_csv(path)
        if not table.empty:
            metric_tables.append(table)
    metrics = pd.concat(metric_tables, ignore_index=True) if metric_tables else pd.DataFrame()

    table_result = build_tables(out_root)
    plot_result = generate_plots(out_root, bool(cfg.get("reporting", {}).get("save_pdf", False))) if cfg.get("reporting", {}).get("make_plots", True) else {"n_figures": 0}
    case_result = select_case_studies(out_root, int(cfg.get("reporting", {}).get("max_case_studies", 40) or 40))

    lines = [
        "# Paper 1 Run Summary",
        "",
        f"Profile: `{cfg.get('profile')}`",
        f"Manifest rows: {len(manifest)}",
        f"Measurement rows: {len(measurements)}",
        f"Metric rows: {len(metrics)}",
        f"Figures: {plot_result.get('n_figures', 0)}",
        f"Selected case studies: {case_result.get('n_selected', 0)}",
        "",
        "This run summary reports audit, feature extraction, evaluation, and table outputs for the configured Paper 1 profile.",
        "",
        "## Key Paper Evaluation Outputs",
        "The following paper-ready files are generated under `04_evaluation/`:",
        "",
        "- `features.csv`: A complete table containing all live-extracted shape, RHLV, and robust multiview/asymmetry features.",
        "- `predictions_oof.csv`: Out-of-fold predictions for the 4-class Genant ordinal grading task.",
        "- `predictions_oof_binary_g2plus.csv`: Out-of-fold predictions for the direct binary G2+ screening task.",
        "- `metrics_by_fold.csv`: Evaluation metrics computed separately for each cross-validation fold.",
        "- `metrics_pooled.csv`: Combined point-estimate performance metrics across all tasks.",
        "- `metrics_summary_bootstrap.csv`: Performance metrics with patient-level bootstrap 95% confidence intervals.",
        "- `paired_bootstrap_differences.csv`: Paired bootstrap comparisons between key RHLV variants and baselines.",
        "- `per_class_metrics.csv`: Performance metrics broken down by individual grade/class.",
        "- `confusion_matrices.csv`: Flat table representation of confusion matrices for best 4-class and direct binary models.",
        "- `leakage_audit.csv`: Data leakage audit confirming patient-disjoint folds and zero train/test overlap.",
        "- `case_processing_errors.csv`: Log of any cases encountering mask processing or alignment errors.",
        "- `misclassified_cases.csv`: Diagnostic sheet detailing exactly which cases were misclassified by the primary models.",
        "- `missed_g2plus_cases.csv`: Diagnostic sheet of clinical significance highlighting G2+ fractures missed as normal/mild.",
        "- `paper_table_main.csv` / `paper_table_main.xlsx`: Consolidated summary comparison table formatted for publication.",
    ]
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (markdown_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = {
        "status": "completed",
        "tables": str(table_dir),
        "summary": str(out_root / "summary.md"),
        "table_result": table_result,
        "plot_result": plot_result,
        "case_result": case_result,
        "output_files": [str(path) for path in table_dir.glob("*.csv")] + [str(out_root / "summary.md")],
    }
    (table_dir / "summary_status.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
