from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    roc_auc_score,
)


def normalize_probabilities(scores: np.ndarray | None, n_classes: int = 4) -> np.ndarray | None:
    if scores is None:
        return None
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 2:
        raise ValueError("scores must be a 2D array")
    if arr.shape[1] < n_classes:
        padded = np.zeros((arr.shape[0], n_classes), dtype=float)
        padded[:, : arr.shape[1]] = arr
        arr = padded
    arr = arr[:, :n_classes]
    arr = np.clip(arr, 0.0, None)
    denom = arr.sum(axis=1, keepdims=True)
    denom[denom <= 0] = 1.0
    return arr / denom


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(cohen_kappa_score(np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int), labels=[0, 1, 2, 3], weights="quadratic"))


def _binary_metrics(y_true_bin: np.ndarray, y_pred_bin: np.ndarray, score: np.ndarray | None, prefix: str) -> dict[str, float | None]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        precision, recall, f1, _ = precision_recall_fscore_support(y_true_bin, y_pred_bin, average="binary", zero_division=0)
        balanced = balanced_accuracy_score(y_true_bin, y_pred_bin)
    
    tn = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    
    denom_spec = tn + fp
    spec = float(tn / denom_spec) if denom_spec > 0 else 0.0
    
    denom_npv = tn + fn
    npv = float(tn / denom_npv) if denom_npv > 0 else 0.0
    
    out: dict[str, float | None] = {
        f"{prefix}_precision": float(precision),
        f"{prefix}_recall": float(recall),
        f"{prefix}_specificity": spec,
        f"{prefix}_ppv": float(precision),
        f"{prefix}_npv": npv,
        f"{prefix}_f1": float(f1),
        f"{prefix}_balanced_accuracy": float(balanced),
    }
    if score is not None and len(np.unique(y_true_bin)) == 2:
        out[f"{prefix}_auroc"] = float(roc_auc_score(y_true_bin, score))
        out[f"{prefix}_auprc"] = float(average_precision_score(y_true_bin, score))
    else:
        out[f"{prefix}_auroc"] = None
        out[f"{prefix}_auprc"] = None
    return out


def canonical_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, float | int | None]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError("y_true and y_pred must have the same length")
    probs = normalize_probabilities(y_score, n_classes=4)

    out: dict[str, float | int | None] = {
        "n": int(len(y_true)),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out.update(
            {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
                "mae": float(mean_absolute_error(y_true, y_pred)),
                "within_1_accuracy": float(np.mean(np.abs(y_true - y_pred) <= 1)),
                "qwk": quadratic_weighted_kappa(y_true, y_pred),
                "linear_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, labels=[0, 1, 2, 3], weights="linear")),
            }
        )

    fracture_true = (y_true >= 1).astype(int)
    fracture_pred = (y_pred >= 1).astype(int)
    fracture_score = None if probs is None else 1.0 - probs[:, 0]
    out.update(_binary_metrics(fracture_true, fracture_pred, fracture_score, "fracture_ge1"))

    severe_true = (y_true >= 2).astype(int)
    severe_pred = (y_pred >= 2).astype(int)
    severe_score = None if probs is None else probs[:, 2:].sum(axis=1)
    out.update(_binary_metrics(severe_true, severe_pred, severe_score, "fracture_ge2"))
    return out
