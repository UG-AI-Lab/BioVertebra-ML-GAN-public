from __future__ import annotations

import numpy as np
import pandas as pd


def assign_cv_folds(
    records: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    label_col: str = "true_grade",
    group_col: str = "patient_id",
) -> pd.DataFrame:
    if records.empty:
        raise ValueError("Cannot assign folds for an empty record table")
    y = records[label_col].astype(int).to_numpy()
    groups = records[group_col].astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    n_splits = max(2, min(int(n_splits), n_groups))

    try:
        from sklearn.model_selection import StratifiedGroupKFold

        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        split_iter = splitter.split(records, y, groups)
        splitter_name = "StratifiedGroupKFold"
    except Exception:
        from sklearn.model_selection import GroupKFold

        splitter = GroupKFold(n_splits=n_splits)
        split_iter = splitter.split(records, y, groups)
        splitter_name = "GroupKFold"

    out = records.copy()
    out["fold"] = -1
    for fold, (_, test_idx) in enumerate(split_iter):
        out.iloc[test_idx, out.columns.get_loc("fold")] = int(fold)

    if (out["fold"] < 0).any():
        raise RuntimeError(f"{splitter_name} did not assign all cases to a fold")
    out.attrs["splitter"] = splitter_name
    out.attrs["n_splits"] = n_splits
    return out


def summarize_folds(records: pd.DataFrame, label_col: str = "true_grade") -> pd.DataFrame:
    if "fold" not in records.columns:
        raise ValueError("records must include a fold column")
    rows = []
    for fold, part in records.groupby("fold"):
        counts = part[label_col].value_counts().reindex([0, 1, 2, 3], fill_value=0)
        rows.append(
            {
                "fold": int(fold),
                "n_cases": int(len(part)),
                "n_patients": int(part["patient_id"].nunique()) if "patient_id" in part else None,
                "grade_0": int(counts.loc[0]),
                "grade_1": int(counts.loc[1]),
                "grade_2": int(counts.loc[2]),
                "grade_3": int(counts.loc[3]),
            }
        )
    return pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)
