from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


def patient_id(case_id: str) -> str:
    text = str(case_id)
    if "_" in text and text.rsplit("_", 1)[-1].isdigit():
        text = text.rsplit("_", 1)[0]
    # Normalize patient ID by removing scanner/series details to get 307 true patients
    text = re.sub(r'_series\d+', '', text)
    return text


def vertebra_level(case_id: str) -> int | None:
    match = re.search(r"_(\d+)$", str(case_id))
    return int(match.group(1)) if match else None


def vertebra_region(level: int | None) -> str:
    if level is None:
        return "unknown"
    if 1 <= level <= 7:
        return "cervical"
    if 8 <= level <= 19:
        return "thoracic"
    if 20 <= level <= 24:
        return "lumbar"
    return "unknown"


def _grade_from_value(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, dict):
        for key in ("grade", "label", "fracture_grade", "genant", "Genant"):
            if key in value and isinstance(value[key], (int, float)) and not isinstance(value[key], bool):
                return int(value[key])
    return None


def _records_from_json_object(obj: Any) -> list[dict]:
    rows: list[dict] = []
    if not isinstance(obj, dict):
        return rows

    for split, mapping in obj.items():
        if not isinstance(mapping, dict):
            continue
        for case_id, value in mapping.items():
            grade = _grade_from_value(value)
            if grade is None:
                continue
            level = vertebra_level(case_id)
            rows.append(
                {
                    "case_id": str(case_id),
                    "patient_id": patient_id(case_id),
                    "vertebra_level": level,
                    "region": vertebra_region(level),
                    "split": str(split).lower(),
                    "true_grade": int(grade),
                }
            )
    return rows


def load_grade_records(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)
    rows = _records_from_json_object(obj)
    if not rows:
        raise ValueError(f"No split/grade records found in {source}")
    df = pd.DataFrame(rows)
    df["true_grade"] = df["true_grade"].astype(int)
    return df.sort_values(["split", "patient_id", "vertebra_level", "case_id"], na_position="last").reset_index(drop=True)


def records_to_grade_map(df: pd.DataFrame) -> dict[str, int]:
    return {str(row.case_id): int(row.true_grade) for row in df.itertuples(index=False)}
