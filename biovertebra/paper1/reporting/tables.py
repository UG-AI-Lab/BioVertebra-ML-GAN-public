from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    md = path.parent / "markdown" / f"{path.stem}.md"
    md.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        md.write_text("No rows available.\n", encoding="utf-8")
    else:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for row in df.head(200).itertuples(index=False):
            lines.append("| " + " | ".join(str(value) for value in row) + " |")
        md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def dataset_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    if manifest.empty:
        return pd.DataFrame()
    cases = manifest.drop_duplicates(["dataset_variant", "case_id"] if "dataset_variant" in manifest.columns else ["case_id"])
    group_cols = [col for col in ["dataset_variant", "split", "region"] if col in cases.columns]
    rows = []
    for keys, group in cases.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        counts = group["true_grade"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "n_patients": int(group["patient_id"].nunique()),
                "n_cases": int(len(group)),
                "grade_0": int(counts.loc[0]),
                "grade_1": int(counts.loc[1]),
                "grade_2": int(counts.loc[2]),
                "grade_3": int(counts.loc[3]),
                "fracture_prevalence_ge1": float((group["true_grade"].astype(int) >= 1).mean()),
                "fracture_prevalence_ge2": float((group["true_grade"].astype(int) >= 2).mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def feature_family_performance_summary(all_metrics: pd.DataFrame, missingness: pd.DataFrame) -> pd.DataFrame:
    if all_metrics.empty or "feature_family" not in all_metrics.columns:
        return pd.DataFrame()

    metric_cols = [
        "qwk",
        "macro_f1",
        "balanced_accuracy",
        "mae",
        "within_1_accuracy",
        "fracture_ge1_f1",
        "fracture_ge2_f1",
    ]
    group_cols = [col for col in ["dataset_variant", "protocol", "pseudo_set", "feature_family", "classifier_name"] if col in all_metrics.columns]
    rows = []
    for keys, group in all_metrics.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        for col in metric_cols:
            if col in group.columns:
                values = pd.to_numeric(group[col], errors="coerce")
                row[f"{col}_median"] = float(values.median()) if values.notna().any() else float("nan")
        if "n" in group.columns:
            row["n_predictions"] = int(pd.to_numeric(group["n"], errors="coerce").fillna(0).sum())
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty or missingness.empty or "feature" not in missingness.columns:
        return out

    family_prefixes = {
        "legacy_rhlv_svm": ["legacy_"],
        "central_rhlv": ["central_"],
        "focal_rhlv": ["focal_"],
        "endplate_rhlv": ["endplate_", "real_endplate_", "fake_endplate_"],
        "fused_counterfactual": ["central_", "focal_", "endplate_", "pair_"],
        "real_height": ["real_height_", "real_bbox_", "real_volume"],
    }
    miss_rows = []
    for family, prefixes in family_prefixes.items():
        mask = missingness["feature"].astype(str).apply(lambda value: any(value.startswith(prefix) for prefix in prefixes))
        subset = missingness[mask]
        if subset.empty:
            continue
        miss = pd.to_numeric(subset.get("missing_fraction", pd.Series(dtype=float)), errors="coerce")
        miss_rows.append(
            {
                "feature_family": family,
                "feature_missing_fraction_median": float(miss.median()) if miss.notna().any() else float("nan"),
                "feature_missing_fraction_max": float(miss.max()) if miss.notna().any() else float("nan"),
                "n_features_in_missingness_summary": int(len(subset)),
            }
        )
    miss_df = pd.DataFrame(miss_rows)
    return out.merge(miss_df, on="feature_family", how="left") if not miss_df.empty else out


def build_tables(out_root: str | Path) -> dict:
    root = Path(out_root)
    table_dir = root / "06_tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    manifest = _read(root / "00_audit" / "case_manifest.csv")
    metrics = []
    for path in sorted((root / "04_evaluation").glob("metrics_*.csv")):
        if path.name.startswith("metrics_by_"):
            continue
        table = _read(path)
        if not table.empty and "protocol" in table.columns:
            metrics.append(table)
    all_metrics = pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame()
    paired = []
    for path in sorted((root / "04_evaluation").glob("paired_comparisons_*.csv")):
        table = _read(path)
        if not table.empty:
            paired.append(table)
    paired_df = pd.concat(paired, ignore_index=True) if paired else pd.DataFrame()
    missingness = _read(root / "03_features" / "feature_missingness.csv")

    table1 = dataset_summary(manifest)
    _write_table(table1, table_dir / "table1_dataset_summary.csv")

    cols = [
        "dataset_variant",
        "protocol",
        "classifier_name",
        "n",
        "qwk",
        "macro_f1",
        "balanced_accuracy",
        "mae",
        "within_1_accuracy",
        "fracture_ge1_f1",
        "fracture_ge2_f1",
    ]
    real = all_metrics[(all_metrics.get("feature_family", pd.Series(dtype=str)).astype(str) == "real_height")]
    table2 = real[[col for col in cols if col in real.columns]].copy() if not real.empty else pd.DataFrame(columns=cols)
    _write_table(table2, table_dir / "table2_real_only_baselines.csv")

    table3 = all_metrics[
        all_metrics.get("feature_family", pd.Series(dtype=str)).astype(str).isin(
            ["legacy_rhlv_svm", "real_height", "central_rhlv", "focal_rhlv", "endplate_rhlv", "fused_counterfactual"]
        )
    ].copy() if not all_metrics.empty else pd.DataFrame()
    paired_delta_available = False
    if not paired_df.empty:
        delta = paired_df[paired_df.get("comparison", pd.Series(dtype=str)).astype(str).eq("fused_vs_real_height")]
        if not delta.empty and {"status", "n_shared_cases"}.issubset(delta.columns):
            n_shared = pd.to_numeric(delta["n_shared_cases"], errors="coerce").fillna(0)
            paired_delta_available = bool((delta["status"].astype(str).eq("completed") & n_shared.gt(0)).any())
        table3["paired_delta_available"] = paired_delta_available
    _write_table(table3, table_dir / "table3_pseudohealthy_value.csv")

    table4 = all_metrics[all_metrics.get("pseudo_set", pd.Series(dtype=str)).astype(str).str.startswith("gan_", na=False)].copy() if not all_metrics.empty else pd.DataFrame()
    _write_table(table4, table_dir / "table4_gan_ablation.csv")

    region_tables = []
    for path in sorted((root / "04_evaluation").glob("metrics_by_region_*.csv")):
        table = _read(path)
        if not table.empty:
            region_tables.append(table)
    table5 = pd.concat(region_tables, ignore_index=True) if region_tables else pd.DataFrame()
    _write_table(table5, table_dir / "table5_region_subgroup.csv")

    crop = all_metrics.copy()
    _write_table(crop, table_dir / "tableS_crop_variant_ablation.csv")
    _write_table(all_metrics, table_dir / "supplementary_all_metrics.csv")
    _write_table(paired_df, table_dir / "supplementary_paired_comparisons.csv")
    _write_table(missingness, table_dir / "supplementary_feature_missingness.csv")
    _write_table(
        feature_family_performance_summary(all_metrics, missingness),
        table_dir / "supplementary_feature_family_performance_summary.csv",
    )
    predictions_schema = pd.DataFrame()
    pred_paths = sorted((root / "04_evaluation").glob("predictions_*.csv"))
    if pred_paths:
        pred = _read(pred_paths[0])
        predictions_schema = pd.DataFrame({"column": list(pred.columns), "dtype": [str(pred[col].dtype) for col in pred.columns]})
    _write_table(predictions_schema, table_dir / "supplementary_all_predictions_schema.csv")
    return {"tables": str(table_dir), "n_metric_rows": int(len(all_metrics))}
