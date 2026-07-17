from __future__ import annotations

import numpy as np

from .grading import canonical_metrics


def paired_bootstrap_delta(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: str = "qwk",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    if not (len(y_true) == len(pred_a) == len(pred_b)):
        raise ValueError("paired bootstrap arrays must have the same length")
    rng = np.random.default_rng(seed)
    n = len(y_true)
    base_a = canonical_metrics(y_true, pred_a).get(metric)
    base_b = canonical_metrics(y_true, pred_b).get(metric)
    deltas = []
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        ma = canonical_metrics(y_true[idx], pred_a[idx]).get(metric)
        mb = canonical_metrics(y_true[idx], pred_b[idx]).get(metric)
        if ma is not None and mb is not None and np.isfinite(ma) and np.isfinite(mb):
            deltas.append(float(ma) - float(mb))
    if not deltas:
        return {"metric": metric, "delta": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    return {
        "metric": metric,
        "model_a": float(base_a) if base_a is not None else float("nan"),
        "model_b": float(base_b) if base_b is not None else float("nan"),
        "delta": float(base_a - base_b) if base_a is not None and base_b is not None else float("nan"),
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
    }
