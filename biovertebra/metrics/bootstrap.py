from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .grading import canonical_metrics


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    metric_fn: Callable[[np.ndarray, np.ndarray, np.ndarray | None], dict] = canonical_metrics,
) -> dict[str, dict[str, float]]:
    if n_bootstrap <= 0 or len(y_true) < 2:
        return {}
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_score_arr = None if y_score is None else np.asarray(y_score)
    values: dict[str, list[float]] = {}
    n = len(y_true)
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        scores = None if y_score_arr is None else y_score_arr[idx]
        metrics = metric_fn(y_true[idx], y_pred[idx], scores)
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                values.setdefault(key, []).append(float(value))
    return {
        key: {
            "mean": float(np.mean(vals)),
            "ci95_low": float(np.percentile(vals, 2.5)),
            "ci95_high": float(np.percentile(vals, 97.5)),
        }
        for key, vals in values.items()
        if vals
    }
