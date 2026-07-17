from __future__ import annotations

import numpy as np

from biovertebra.metrics.grading import canonical_metrics


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    return canonical_metrics(np.asarray(y_true), np.asarray(y_pred), None if y_score is None else np.asarray(y_score))

