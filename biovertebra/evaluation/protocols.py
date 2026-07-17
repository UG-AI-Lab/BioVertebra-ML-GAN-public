from __future__ import annotations

import pandas as pd

from biovertebra.core.splits import assign_cv_folds


def attach_protocol_columns(features: pd.DataFrame, records: pd.DataFrame, protocol: str, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    base_cols = ["case_id", "patient_id", "vertebra_level", "region", "split", "true_grade"]
    out = features.copy()
    missing = [col for col in base_cols if col not in out.columns]
    if missing:
        out = out.merge(records[base_cols], on="case_id", how="left", suffixes=("", "_records"))
        for col in base_cols:
            alt = f"{col}_records"
            if alt in out.columns:
                out[col] = out[col].fillna(out[alt]) if col in out.columns else out[alt]
                out = out.drop(columns=[alt])
    if protocol == "cv5":
        folded = assign_cv_folds(records, n_splits=n_splits, seed=seed)[["case_id", "fold"]]
        out = out.drop(columns=["fold"], errors="ignore").merge(folded, on="case_id", how="left")
    else:
        out["fold"] = -1
    return out
