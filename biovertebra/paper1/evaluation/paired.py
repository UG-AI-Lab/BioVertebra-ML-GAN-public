from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import compute_metrics
from biovertebra.core.records import patient_id


PAIRED_COLUMNS = [
    "comparison",
    "metric",
    "status",
    "n_shared_cases",
    "metric_a",
    "metric_b",
    "delta_b_minus_a",
    "ci95_low",
    "ci95_high",
    "reason",
]

PAIRING_KEYS = ["dataset_variant", "case_id", "protocol"]


def _matches(df: pd.DataFrame, filters: dict) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for key, value in (filters or {}).items():
        if key not in df.columns or value is None:
            continue
        mask &= df[key].astype(str).eq(str(value))
    return mask


def _metric_value(y_true, y_pred, metric: str, protocol: str, scores: np.ndarray | None = None) -> float:
    from .protocols import compute_metrics_for_protocol
    return float(compute_metrics_for_protocol(y_true, y_pred, scores, protocol).get(metric, np.nan))


def _skipped_comparison(name: str, metrics: list[str], reason: str) -> pd.DataFrame:
    metric_names = metrics or [pd.NA]
    rows = [
        {
            "comparison": name,
            "metric": metric,
            "status": "skipped",
            "n_shared_cases": 0,
            "metric_a": np.nan,
            "metric_b": np.nan,
            "delta_b_minus_a": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "reason": reason,
        }
        for metric in metric_names
    ]
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def paired_comparison(
    predictions: pd.DataFrame,
    *,
    name: str,
    model_a: dict,
    model_b: dict,
    metrics: list[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    a = predictions[_matches(predictions, model_a)].copy()
    b = predictions[_matches(predictions, model_b)].copy()
    if a.empty or b.empty:
        return _skipped_comparison(name, metrics, "missing_model_predictions")
    missing_keys = [key for key in PAIRING_KEYS if key not in a.columns or key not in b.columns]
    if missing_keys:
        return _skipped_comparison(name, metrics, f"missing_pairing_keys:{','.join(missing_keys)}")
    merged = a.merge(b, on=PAIRING_KEYS, suffixes=("_a", "_b"))
    if merged.empty:
        return _skipped_comparison(name, metrics, "no_shared_cases")

    y_true = merged["true_grade_a"].astype(int).to_numpy()
    y_pred_a = merged["pred_grade_a"].astype(int).to_numpy()
    y_pred_b = merged["pred_grade_b"].astype(int).to_numpy()
    
    if "patient_id_a" in merged.columns:
        patient_ids = merged["patient_id_a"].apply(patient_id).to_numpy()
    else:
        patient_ids = merged["case_id"].apply(patient_id).to_numpy()
    unique_patients = np.unique(patient_ids)
    n_patients = len(unique_patients)
    
    patient_to_indices = {pid: np.where(patient_ids == pid)[0] for pid in unique_patients}
    
    protocol = str(merged["protocol"].iloc[0]) if not merged.empty else "predefined_cv5"
    
    score_cols_a = [f"prob_grade_{i}_a" for i in range(4)]
    score_cols_b = [f"prob_grade_{i}_b" for i in range(4)]
    has_scores_a = all(col in merged.columns for col in score_cols_a)
    has_scores_b = all(col in merged.columns for col in score_cols_b)
    scores_a_all = merged[score_cols_a].to_numpy(dtype=float) if has_scores_a else None
    scores_b_all = merged[score_cols_b].to_numpy(dtype=float) if has_scores_b else None
    
    rng = np.random.default_rng(seed)
    rows = []
    for metric in metrics:
        value_a = _metric_value(y_true, y_pred_a, metric, protocol, scores_a_all)
        value_b = _metric_value(y_true, y_pred_b, metric, protocol, scores_b_all)
        delta = value_b - value_a
        boot = []
        if n_bootstrap > 0 and n_patients > 0:
            for _ in range(int(n_bootstrap)):
                sampled_pids = rng.choice(unique_patients, size=n_patients, replace=True)
                indices_list = [patient_to_indices[pid] for pid in sampled_pids]
                if not indices_list:
                    continue
                idx = np.concatenate(indices_list)
                
                sub_y_true = y_true[idx]
                sub_y_pred_a = y_pred_a[idx]
                sub_y_pred_b = y_pred_b[idx]
                sub_scores_a = scores_a_all[idx] if scores_a_all is not None else None
                sub_scores_b = scores_b_all[idx] if scores_b_all is not None else None
                
                val_a = _metric_value(sub_y_true, sub_y_pred_a, metric, protocol, sub_scores_a)
                val_b = _metric_value(sub_y_true, sub_y_pred_b, metric, protocol, sub_scores_b)
                boot.append(val_b - val_a)
                
        rows.append(
            {
                "comparison": name,
                "status": "completed",
                "metric": metric,
                "n_shared_cases": int(len(y_true)),
                "metric_a": value_a,
                "metric_b": value_b,
                "delta_b_minus_a": delta,
                "ci95_low": float(np.nanpercentile(boot, 2.5)) if boot else np.nan,
                "ci95_high": float(np.nanpercentile(boot, 97.5)) if boot else np.nan,
                "reason": "",
            }
        )
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def default_paired_comparisons(cfg: dict) -> list[dict]:
    configured = cfg.get("evaluation", {}).get("paired_comparisons")
    if configured:
        return list(configured)
    return [
        {
            "name": "original_scaled_vs_original_noscale",
            "model_a": {"feature_family": "original_healthivert_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "original_noscale_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "metrics": ["qwk", "macro_f1", "mae"],
        },
        {
            "name": "legacy_scalefree_vs_original_noscale",
            "model_a": {"feature_family": "legacy_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "original_noscale_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "metrics": ["qwk", "macro_f1", "mae"],
        },
        {
            "name": "legacy_scalefree_vs_robust_lr",
            "model_a": {"feature_family": "legacy_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "robust_lr_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "metrics": ["qwk", "macro_f1", "mae"],
        },
        {
            "name": "legacy_scalefree_vs_legacy_aux",
            "model_a": {"feature_family": "legacy_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "metrics": ["qwk", "macro_f1", "mae"],
        },
        {
            "name": "legacy_aux_svm_vs_logistic",
            "model_a": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "logistic_regression_balanced"},
            "metrics": ["qwk", "macro_f1", "mae"],
        },
        {
            "name": "legacy_scalefree_svm_vs_hgb",
            "model_a": {"feature_family": "legacy_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "legacy_rhlv_svm", "classifier_name": "hist_gradient_boosting"},
            "metrics": ["qwk", "macro_f1", "mae"],
        },
        {
            "name": "legacy_aux_svm_vs_hgb",
            "model_a": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "hist_gradient_boosting"},
            "metrics": ["qwk", "macro_f1", "mae"],
        },
    ]
