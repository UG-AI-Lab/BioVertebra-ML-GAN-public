from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


CLASSIFIER_REGISTRY = {
    "linear_svm_balanced",
    "legacy_linear_svc_balanced",
    "logistic_regression_balanced",
    "rbf_svm_balanced",
    "genant_rule",
    "hist_gradient_boosting",
}


def build_classifier(name: str, seed: int = 42) -> Pipeline:
    if name == "linear_svm_balanced":
        model = LinearSVC(class_weight="balanced", random_state=seed, dual="auto", max_iter=10000)
    elif name == "legacy_linear_svc_balanced":
        model = SVC(kernel="linear", class_weight="balanced", C=1.0, probability=True, random_state=seed)
    elif name == "logistic_regression_balanced":
        model = LogisticRegression(class_weight="balanced", random_state=seed, max_iter=10000)
    elif name == "rbf_svm_balanced":
        model = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=seed)
    elif name == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier
        try:
            model = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
        except TypeError:
            # Fallback for scikit-learn < 1.2 which does not support class_weight
            model = HistGradientBoostingClassifier(random_state=seed)
    else:
        raise ValueError(f"Unsupported classifier: {name}")
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])


def genant_rule_predict(values, thresholds: dict | None = None) -> np.ndarray:
    thresholds = thresholds or {}
    t1 = float(thresholds.get("grade1", 0.20))
    t2 = float(thresholds.get("grade2", 0.25))
    t3 = float(thresholds.get("grade3", 0.40))
    arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    pred = np.zeros(len(arr), dtype=int)
    pred[arr >= t1] = 1
    pred[arr >= t2] = 2
    pred[arr >= t3] = 3
    pred[~np.isfinite(arr)] = 0
    return pred


def predict_with_scores(estimator: Pipeline, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    pred = estimator.predict(x).astype(int)
    model = estimator.named_steps["model"]
    if hasattr(estimator, "predict_proba"):
        try:
            probs = estimator.predict_proba(x)
            classes = getattr(model, "classes_", np.arange(probs.shape[1])).astype(int)
            full = np.zeros((len(x), 4), dtype=float)
            for idx, cls in enumerate(classes):
                if 0 <= cls <= 3:
                    full[:, cls] = probs[:, idx]
            denom = full.sum(axis=1, keepdims=True)
            denom[denom <= 0] = 1.0
            return pred, full / denom
        except Exception:
            pass
    if hasattr(estimator, "decision_function"):
        try:
            scores = estimator.decision_function(x)
            if scores.ndim == 1 or (scores.ndim == 2 and scores.shape[1] == 1):
                scores_flat = scores.ravel()
                prob_pos = 1.0 / (1.0 + np.exp(-np.clip(scores_flat, -500, 500)))
                probs = np.column_stack([1.0 - prob_pos, prob_pos])
            else:
                exps = np.exp(scores - np.max(scores, axis=1, keepdims=True))
                probs = exps / exps.sum(axis=1, keepdims=True)
            classes = getattr(model, "classes_", np.arange(probs.shape[1])).astype(int)
            full = np.zeros((len(x), 4), dtype=float)
            for idx, cls in enumerate(classes):
                if 0 <= cls <= 3:
                    full[:, cls] = probs[:, idx]
            denom = full.sum(axis=1, keepdims=True)
            denom[denom <= 0] = 1.0
            return pred, full / denom
        except Exception:
            pass
    return pred, None
