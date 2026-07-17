from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .folds import validate_patient_fold_integrity


def _grade_distribution(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["n_cases", "grade_0", "grade_1", "grade_2", "grade_3"])
    subset = ["dataset_variant", "case_id"] if "dataset_variant" in df.columns else ["case_id"]
    base = df.drop_duplicates(subset)
    rows = []
    for keys, group in base.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        counts = group["true_grade"].value_counts().reindex([0, 1, 2, 3], fill_value=0)
        row = dict(zip(group_cols, keys))
        row["n_cases"] = int(len(group))
        for grade in range(4):
            row[f"grade_{grade}"] = int(counts.loc[grade])
        rows.append(row)
    return pd.DataFrame(rows)


def write_audit_tables(manifest: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    subset = ["dataset_variant", "case_id"] if "dataset_variant" in manifest.columns else ["case_id"]
    base = manifest.drop_duplicates(subset)
    if "dataset_variant" in base.columns:
        (
            base.groupby("dataset_variant", dropna=False)
            .agg(
                n_cases=("case_id", "size"),
                n_patients=("patient_id", "nunique"),
                ct_present=("ct_exists", "sum"),
                real_masks_present=("real_mask_exists", "sum"),
            )
            .reset_index()
            .to_csv(out / "dataset_variant_summary.csv", index=False)
        )
    else:
        pd.DataFrame().to_csv(out / "dataset_variant_summary.csv", index=False)
    shape_cols = [col for col in ["dataset_variant", "crop_shape", "si_axis", "ap_axis", "lr_axis", "spacing_source", "spacing_si", "spacing_ap", "spacing_lr"] if col in base]
    base[shape_cols].drop_duplicates().to_csv(out / "shape_audit.csv", index=False)
    target_cols = [col for col in ["dataset_variant", "case_id", "target_id", "vertebra_level", "region"] if col in base]
    base[target_cols].to_csv(out / "target_id_audit.csv", index=False)
    _grade_distribution(base, ["split"]).to_csv(out / "split_grade_distribution.csv", index=False)
    _grade_distribution(base, ["fold_all"]).to_csv(out / "fold_grade_distribution.csv", index=False)
    _grade_distribution(base, ["region"]).to_csv(out / "region_grade_distribution.csv", index=False)
    overlap = validate_patient_fold_integrity(base, "fold_all")
    overlap.to_csv(out / "patient_overlap_report.csv", index=False)
    group_cols = ["dataset_variant", "pseudo_set"] if "dataset_variant" in manifest.columns else ["method_name"]
    coverage = (
        manifest.groupby(group_cols, dropna=False)
        .agg(
            n_rows=("case_id", "size"),
            n_cases=("case_id", "nunique"),
            real_masks_present=("real_mask_exists", "sum"),
            pseudo_masks_present=("pseudo_mask_exists", "sum"),
            warnings=("status", lambda s: int((s == "warning").sum())),
            errors=("status", lambda s: int((s == "error").sum())),
        )
        .reset_index()
    )
    coverage.to_csv(out / "method_coverage.csv", index=False)
    warn_cols = [col for col in ["dataset_variant", "case_id", "pseudo_set", "method_name", "status", "reason"] if col in manifest.columns]
    warnings = manifest[manifest["status"].isin(["warning", "error"])][warn_cols]
    payload = {
        "n_warnings": int((manifest["status"] == "warning").sum()),
        "n_errors": int((manifest["status"] == "error").sum()),
        "items": warnings.head(200).to_dict(orient="records"),
    }
    (out / "warnings.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
