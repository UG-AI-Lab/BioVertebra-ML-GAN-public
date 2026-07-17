from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from biovertebra.core.splits import assign_cv_folds


def _fold_number(key: Any) -> int | None:
    text = str(key)
    if text.startswith("fold_"):
        text = text.split("fold_", 1)[1]
    try:
        return int(text)
    except Exception:
        return None


def _load_fold_object(path: str | Path) -> Any:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _rows_from_fold_object(obj: Any, current_fold: int | None = None) -> list[dict]:
    rows: list[dict] = []
    if isinstance(obj, dict):
        if "folds" in obj:
            return _rows_from_fold_object(obj["folds"], current_fold)
        if current_fold is not None and any(key in obj for key in ("test", "case_ids", "cases")):
            cases = obj.get("test", obj.get("case_ids", obj.get("cases", [])))
            if isinstance(cases, dict):
                cases = cases.keys()
            for case_id in cases:
                rows.append({"case_id": str(case_id), "fold": int(current_fold)})
            return rows
        for key, value in obj.items():
            fold = _fold_number(key)
            if fold is not None and isinstance(value, (dict, list)):
                rows.extend(_rows_from_fold_object(value, fold))
                continue
            if isinstance(value, dict) and ("case_ids" in value or "cases" in value):
                cases = value.get("case_ids", value.get("cases", []))
                fold_value = value.get("fold", key)
                for case_id in cases:
                    rows.append({"case_id": str(case_id), "fold": int(fold_value)})
            elif isinstance(value, list):
                if current_fold is None:
                    fold_value = _fold_number(key)
                    if fold_value is None:
                        continue
                else:
                    fold_value = current_fold
                for case_id in value:
                    rows.append({"case_id": str(case_id), "fold": int(fold_value)})
            else:
                fold_value = _fold_number(value)
                if fold_value is not None:
                    rows.append({"case_id": str(key), "fold": int(fold_value)})
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                case_id = item.get("case_id")
                fold = item.get("fold")
                if case_id is not None and fold is not None:
                    rows.append({"case_id": str(case_id), "fold": int(fold)})
            elif current_fold is not None:
                rows.append({"case_id": str(item), "fold": int(current_fold)})
    return rows


def load_predefined_folds(path: str | Path) -> pd.DataFrame:
    rows = _rows_from_fold_object(_load_fold_object(path))
    if not rows:
        raise ValueError(f"No fold assignments found in {path}")
    folds = pd.DataFrame(rows)
    duplicated = folds[folds["case_id"].duplicated(keep=False)]
    if not duplicated.empty:
        cases = sorted(duplicated["case_id"].unique())
        raise ValueError(f"Duplicate fold assignments for case_id values: {cases[:10]}")
    return folds.sort_values(["fold", "case_id"]).reset_index(drop=True)


def attach_folds(records: pd.DataFrame, cfg: dict, fold_key: str = "all") -> pd.DataFrame:
    out = records.copy()
    predefined = cfg.get("paths", {}).get("predefined_folds", {}).get(fold_key)
    target_col = f"fold_{fold_key}"
    if predefined and Path(str(predefined)).exists():
        folds = load_predefined_folds(predefined).rename(columns={"fold": target_col})
        out = out.merge(folds, on="case_id", how="left")
    else:
        n_splits = int(cfg.get("evaluation", {}).get("cv_splits", 5) or 5)
        folded = assign_cv_folds(out, n_splits=n_splits, seed=int(cfg.get("project", {}).get("seed", 42)))
        out[target_col] = folded["fold"].astype(int)

    missing = out[target_col].isna()
    if missing.any():
        missing_cases = out.loc[missing, "case_id"].astype(str).tolist()
        raise ValueError(f"Missing {target_col} assignments for {len(missing_cases)} cases")
    out[target_col] = out[target_col].astype(int)
    return out


def validate_patient_fold_integrity(records: pd.DataFrame, fold_col: str = "fold_all") -> pd.DataFrame:
    rows = []
    if records.empty or fold_col not in records.columns:
        return pd.DataFrame(columns=["patient_id", "folds", "status"])
    for patient_id, group in records.groupby("patient_id"):
        folds = sorted(int(v) for v in group[fold_col].dropna().unique())
        rows.append(
            {
                "patient_id": patient_id,
                "folds": ",".join(str(v) for v in folds),
                "status": "ok" if len(folds) <= 1 else "patient_overlap_across_folds",
            }
        )
    return pd.DataFrame(rows)
