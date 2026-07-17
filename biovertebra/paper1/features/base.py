from __future__ import annotations

import pandas as pd


def add_level_region_features(row: dict, vertebra_level: int | float | None, region: str | None) -> dict:
    row["vertebra_level"] = vertebra_level
    row["region_thoracic"] = 1 if str(region).lower() == "thoracic" else 0
    row["region_lumbar"] = 1 if str(region).lower() == "lumbar" else 0
    return row


def feature_missingness(measurements: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in measurements.columns:
        rows.append(
            {
                "feature": col,
                "missing": int(measurements[col].isna().sum()),
                "missing_fraction": float(measurements[col].isna().mean()) if len(measurements) else 0.0,
            }
        )
    return pd.DataFrame(rows)

