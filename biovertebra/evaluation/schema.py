from __future__ import annotations

import pandas as pd


CANONICAL_PREDICTION_COLUMNS = [
    "case_id",
    "patient_id",
    "vertebra_level",
    "region",
    "split",
    "fold",
    "label_policy",
    "true_grade",
    "pred_grade",
    "prob_grade_0",
    "prob_grade_1",
    "prob_grade_2",
    "prob_grade_3",
    "feature_family",
    "model_name",
    "protocol",
]


def canonicalize_prediction_table(df: pd.DataFrame, defaults: dict | None = None) -> pd.DataFrame:
    defaults = defaults or {}
    out = df.copy()
    aliases = {
        "label": "true_grade",
        "grade": "true_grade",
        "y_true": "true_grade",
        "prediction": "pred_grade",
        "pred": "pred_grade",
        "y_pred": "pred_grade",
    }
    for old, new in aliases.items():
        if old in out.columns and new not in out.columns:
            out = out.rename(columns={old: new})
    for col in CANONICAL_PREDICTION_COLUMNS:
        if col not in out.columns:
            out[col] = defaults.get(col, pd.NA)
    for col in ["true_grade", "pred_grade", "vertebra_level"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out[CANONICAL_PREDICTION_COLUMNS + [c for c in out.columns if c not in CANONICAL_PREDICTION_COLUMNS]]
