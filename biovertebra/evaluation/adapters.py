from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schema import canonicalize_prediction_table


def load_external_prediction_table(path: str | Path, defaults: dict | None = None) -> pd.DataFrame:
    source = Path(path)
    if source.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(source)
    else:
        df = pd.read_csv(source)
    return canonicalize_prediction_table(df, defaults=defaults)
