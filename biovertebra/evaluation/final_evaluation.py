#!/usr/bin/env python3
"""
Paper1 Final Evaluation Pipeline Runner.

Directly addresses medical imaging reviewer critiques by automating the entire
Paper1 Final Evaluation Plan. This script:
1. Pools fold-local predictions across folds 0-4 to create the clinical out-of-sample prediction table.
2. Formats and validates the Out-of-Fold predefined 5-fold feature CV table.
3. Conducts mathematically rigorous Patient-Level Bootstrapping (1000 resamples) to compute 95% CIs.
4. Performs statistical pairwise comparative deltas vs the HealthiVer-style baseline with p-values.
5. Runs Thoracic vs. Lumbar subgroup analyses with bootstrap CIs.
6. Audits patient overlap hard gates and performs G2+ clinical error analyses.
7. Produces machine-readable source CSVs for confusion matrices and PR curves.
"""

import os
import sys
import argparse
import warnings
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

from biovertebra.core.records import patient_id

from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

def quadratic_weighted_kappa(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if y_true.size == 0 or y_pred.size == 0:
        return np.nan
    min_val = min(y_true.min(), y_pred.min(), 0)
    max_val = max(y_true.max(), y_pred.max(), 3)
    n_classes = max_val - min_val + 1
    
    # High-speed numpy confusion matrix
    cm = np.bincount(n_classes * (y_true - min_val) + (y_pred - min_val), minlength=n_classes**2).reshape(n_classes, n_classes)
    
    weights = np.zeros((n_classes, n_classes))
    for i in range(n_classes):
        for j in range(n_classes):
            weights[i, j] = ((i - j) ** 2) / ((n_classes - 1) ** 2)
            
    hist_true = np.bincount(y_true - min_val, minlength=n_classes)
    hist_pred = np.bincount(y_pred - min_val, minlength=n_classes)
    expected = np.outer(hist_true, hist_pred).astype(float)
    expected /= expected.sum()
    cm_norm = cm.astype(float) / cm.sum()
    weighted_observed = np.sum(weights * cm_norm)
    weighted_expected = np.sum(weights * expected)
    if weighted_expected == 0:
        return 1.0 if weighted_observed == 0 else 0.0
    return float(1.0 - (weighted_observed / weighted_expected))

def fast_auroc(y_true, y_score):
    if len(np.unique(y_score)) <= 1:
        return 0.5
    desc_score_indices = np.argsort(y_score, kind="mergesort")[::-1]
    y_true = y_true[desc_score_indices]
    y_score = y_score[desc_score_indices]
    
    distinct_value_indices = np.where(np.diff(y_score) != 0)[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]
    
    tps = np.cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    
    n_positive = tps[-1]
    n_negative = fps[-1]
    
    if n_positive == 0 or n_negative == 0:
        return np.nan
        
    tpr = tps / n_positive
    fpr = fps / n_negative
    
    # Version-independent trapezoidal rule integration
    return float(np.sum(0.5 * (tpr[:-1] + tpr[1:]) * np.diff(fpr)))

def fast_auprc(y_true, y_score):
    n_positive = np.sum(y_true)
    if n_positive == 0:
        return np.nan
    if len(np.unique(y_score)) <= 1:
        return float(n_positive / len(y_true))
        
    desc_score_indices = np.argsort(y_score, kind="mergesort")[::-1]
    y_true = y_true[desc_score_indices]
    y_score = y_score[desc_score_indices]
    
    distinct_value_indices = np.where(np.diff(y_score) != 0)[0]
    threshold_idxs = np.r_[distinct_value_indices, y_true.size - 1]
    
    tps = np.cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    
    precision = tps / (tps + fps)
    recall = tps / n_positive
    
    prec_diff = np.diff(np.r_[0, recall])
    return float(np.sum(prec_diff * precision))

def calculate_metrics_for_df(df: pd.DataFrame) -> dict:
    y_true = df["true_grade"].to_numpy().astype(int)
    y_pred = df["pred_grade"].to_numpy().astype(int)
    
    if len(y_true) == 0:
        return {}
        
    is_binary = False
    if "protocol" in df.columns:
        prots = df["protocol"].dropna().unique()
        if len(prots) == 1 and prots[0] == "direct_binary_ge2":
            is_binary = True

    # High-speed vectorized accuracy & MAE
    acc = float(np.mean(y_true == y_pred))
    
    if is_binary:
        mae = np.nan
        within_1 = np.nan
        macro_f1 = np.nan
        balanced_acc = np.nan
        qwk = np.nan
        yt_ge2 = y_true
        yp_ge2 = y_pred
    else:
        mae = float(np.mean(np.abs(y_true - y_pred)))
        within_1 = float(np.mean(np.abs(y_true - y_pred) <= 1))
        
        # High-speed Macro F1 & Balanced Accuracy
        f1s = []
        recalls = []
        for c in range(4):
            tp = np.sum((y_true == c) & (y_pred == c))
            fp = np.sum((y_true != c) & (y_pred == c))
            fn = np.sum((y_true == c) & (y_pred != c))
            
            # Recall
            true_count = tp + fn
            recalls.append(tp / true_count if true_count else 0.0)
            
            # F1
            denom = 2 * tp + fp + fn
            f1s.append(2 * tp / denom if denom else 0.0)
            
        macro_f1 = float(np.mean(f1s))
        balanced_acc = float(np.mean(recalls))
        qwk = quadratic_weighted_kappa(y_true, y_pred)
        
        # Binary clinical readouts (Grade >= 2 vs 0+1)
        yt_ge2 = (y_true >= 2).astype(int)
        yp_ge2 = (y_pred >= 2).astype(int)
    
    metrics = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "qwk": qwk,
        "balanced_accuracy": balanced_acc,
        "mae": mae,
        "within_1_accuracy": within_1
    }
    
    tp2 = np.sum((yt_ge2 == 1) & (yp_ge2 == 1))
    tn2 = np.sum((yt_ge2 == 0) & (yp_ge2 == 0))
    fp2 = np.sum((yt_ge2 == 0) & (yp_ge2 == 1))
    fn2 = np.sum((yt_ge2 == 1) & (yp_ge2 == 0))
    
    metrics["ge2_sens"] = float(tp2 / (tp2 + fn2)) if (tp2 + fn2) else 0.0
    metrics["ge2_spec"] = float(tn2 / (tn2 + fp2)) if (tn2 + fp2) else 0.0
    metrics["ge2_prec"] = float(tp2 / (tp2 + fp2)) if (tp2 + fp2) else 0.0
    metrics["ge2_npv"] = float(tn2 / (tn2 + fn2)) if (tn2 + fn2) else 0.0
    metrics["ge2_f1"] = float(2 * tp2 / (2 * tp2 + fp2 + fn2)) if (2 * tp2 + fp2 + fn2) else 0.0
    
    # AUROC/AUPRC
    metrics["ge2_auroc"] = np.nan
    metrics["ge2_auprc"] = np.nan
    
    prob_cols = [f"prob_grade_{i}" for i in range(4)]
    if all(col in df.columns for col in prob_cols):
        y_prob = df[prob_cols].to_numpy(dtype=float)
        if not np.isnan(y_prob).all():
            try:
                if is_binary:
                    y_score2 = y_prob[:, 1]
                else:
                    y_score2 = y_prob[:, 2] + y_prob[:, 3]
                if len(np.unique(yt_ge2)) == 2:
                    metrics["ge2_auroc"] = fast_auroc(yt_ge2, y_score2)
                    metrics["ge2_auprc"] = fast_auprc(yt_ge2, y_score2)
            except Exception:
                pass
                
    return metrics

def run_patient_level_bootstrapping(df: pd.DataFrame, n_bootstrap: int, seed: int, output_path_4class: Path, output_path_ge2: Path, is_region_subgroup: bool = False, group_extra: list = []) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    patient_ids = df["patient_id"].unique()
    n_patients = len(patient_ids)
    
    # Metrics to track
    multiclass_metrics = ["qwk", "macro_f1", "balanced_accuracy", "mae", "within_1_accuracy"]
    binary_metrics = ["ge2_auprc", "ge2_auroc", "ge2_sens", "ge2_spec", "ge2_prec", "ge2_npv", "ge2_f1"]
    all_metrics = multiclass_metrics + binary_metrics
    
    # Pre-build lookup dictionaries for speed
    group_cols = ["protocol", "model_name", "feature_family", "classifier_name", "pseudo_set", "is_primary"] + group_extra
    group_cols = [c for c in group_cols if c in df.columns]
    
    # Split input df into combinations
    combinations = []
    for keys, sub_df in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        combo_info = dict(zip(group_cols, keys))
        # Reset index to make iloc lookup clean and fast
        sub_df = sub_df.reset_index(drop=True)
        # Pre-group patient row indices
        patient_indices = {pid: grp.index.to_numpy() for pid, grp in sub_df.groupby("patient_id")}
        combinations.append((combo_info, patient_indices, sub_df))
        
    print(f"Bootstrapping {len(combinations)} model configurations...")
    
    # Store all runs for final CI bounds
    all_pe_rows = []
    bootstrap_replicates = []
    
    for combo_info, patient_indices, sub_df in combinations:
        pe = calculate_metrics_for_df(sub_df)
        
        sub_patient_ids = sub_df["patient_id"].unique()
        n_sub_patients = len(sub_patient_ids)
        
        # Iteration runs storage
        boot_metrics = {m: [] for m in all_metrics}
        
        # Pre-group patient indices lookups
        for boot_idx in range(n_bootstrap):
            resampled_pids = rng.choice(sub_patient_ids, size=n_sub_patients, replace=True)
            resampled_idxs = [patient_indices[pid] for pid in resampled_pids]
            
            if resampled_idxs:
                flat_idx = np.concatenate(resampled_idxs)
                boot_df = sub_df.iloc[flat_idx]
                metrics = calculate_metrics_for_df(boot_df)
                
                # Save replicates for auditability
                pid_hash = hashlib.md5(",".join(resampled_pids).encode('utf-8')).hexdigest()
                for m, val in metrics.items():
                    if m in all_metrics and np.isfinite(val):
                        boot_metrics[m].append(val)
                        bootstrap_replicates.append({
                            **combo_info,
                            "bootstrap_index": boot_idx,
                            "sampled_patient_ids_hash": pid_hash,
                            "metric": m,
                            "value": val
                        })
                        
        # Save metrics summaries with CIs
        pe_row = {**combo_info, "n_patients": n_sub_patients, "n_cases": len(sub_df), "n_bootstrap": n_bootstrap, "bootstrap_unit": "patient_id", "seed": seed}
        for m in all_metrics:
            val_pe = pe.get(m, np.nan)
            vals = boot_metrics[m]
            low = np.percentile(vals, 2.5) if vals else np.nan
            high = np.percentile(vals, 97.5) if vals else np.nan
            
            pe_row[f"{m}_point"] = val_pe
            pe_row[f"{m}_ci_low"] = low
            pe_row[f"{m}_ci_high"] = high
            
        all_pe_rows.append(pe_row)
        
    df_results = pd.DataFrame(all_pe_rows)
    df_replicates = pd.DataFrame(bootstrap_replicates)
    
    # Format and save
    df_4class = df_results[group_cols + ["n_patients", "n_cases", "n_bootstrap", "bootstrap_unit", "seed"] + [c for c in df_results.columns if any(m in c for m in multiclass_metrics)]].copy()
    df_ge2 = df_results[group_cols + ["n_patients", "n_cases", "n_bootstrap", "bootstrap_unit", "seed"] + [c for c in df_results.columns if any(m in c for m in binary_metrics)]].copy()
    
    df_4class.to_csv(output_path_4class, index=False)
    df_ge2.to_csv(output_path_ge2, index=False)
    
    # Save bootstrap replicates in supplement directory
    supp_dir = output_path_4class.parents[2] / "supplement"
    supp_dir.mkdir(parents=True, exist_ok=True)
    df_replicates.to_csv(supp_dir / f"bootstrap_replicates_{output_path_4class.stem}_{output_path_4class.parent.name}.csv", index=False)
    
    print(f"Saved 4-class and Grade >= 2 bootstrap results to: {output_path_4class.parent}")
    return df_results

def compute_pairwise_comparisons(df_boot: pd.DataFrame, df_raw: pd.DataFrame, baseline_ff: str, output_path: Path) -> None:
    # Build unique combinations key list from raw dataframe to locate baseline and comparison models
    raw_keys = set()
    for _, row in df_raw.iterrows():
        key = (
            row["feature_family"],
            row["protocol"],
            row["classifier_name"],
            row["pseudo_set"]
        )
        raw_keys.add(key)
        
    proto_sets = set((k[1], k[3]) for k in raw_keys)
    
    comparison_specs = [
        {
            "name": "original_scaled_vs_original_noscale",
            "model_a": {"feature_family": "original_healthivert_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "original_noscale_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"}
        },
        {
            "name": "legacy_scalefree_vs_original_noscale",
            "model_a": {"feature_family": "legacy_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "original_noscale_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"}
        },
        {
            "name": "legacy_scalefree_vs_robust_lr",
            "model_a": {"feature_family": "legacy_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "robust_lr_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"}
        },
        {
            "name": "legacy_scalefree_vs_legacy_aux",
            "model_a": {"feature_family": "legacy_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"}
        },
        {
            "name": "legacy_aux_svm_vs_logistic",
            "model_a": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "logistic_regression_balanced"}
        },
        {
            "name": "legacy_scalefree_svm_vs_hgb",
            "model_a": {"feature_family": "legacy_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "legacy_rhlv_svm", "classifier_name": "hist_gradient_boosting"}
        },
        {
            "name": "legacy_aux_svm_vs_hgb",
            "model_a": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "legacy_linear_svc_balanced"},
            "model_b": {"feature_family": "legacy_aux_rhlv_svm", "classifier_name": "hist_gradient_boosting"}
        }
    ]
    
    comparisons = []
    
    # 1. Generic comparisons against baseline_ff
    for (ff, protocol, classifier_name, pseudo_set) in raw_keys:
        if ff != baseline_ff:
            comparisons.append({
                "name": f"{ff} vs {baseline_ff}",
                "model_a": {"feature_family": baseline_ff, "classifier_name": classifier_name, "protocol": protocol, "pseudo_set": pseudo_set},
                "model_b": {"feature_family": ff, "classifier_name": classifier_name, "protocol": protocol, "pseudo_set": pseudo_set}
            })
            
    # 2. Specific comparisons
    for spec in comparison_specs:
        for (protocol, pseudo_set) in proto_sets:
            key_a = (spec["model_a"]["feature_family"], protocol, spec["model_a"]["classifier_name"], pseudo_set)
            key_b = (spec["model_b"]["feature_family"], protocol, spec["model_b"]["classifier_name"], pseudo_set)
            if key_a in raw_keys and key_b in raw_keys:
                comparisons.append({
                    "name": spec["name"],
                    "model_a": {"feature_family": spec["model_a"]["feature_family"], "classifier_name": spec["model_a"]["classifier_name"], "protocol": protocol, "pseudo_set": pseudo_set},
                    "model_b": {"feature_family": spec["model_b"]["feature_family"], "classifier_name": spec["model_b"]["classifier_name"], "protocol": protocol, "pseudo_set": pseudo_set}
                })
                
    delta_rows = []
    seed_val = int(df_boot["seed"].iloc[0]) if not df_boot.empty and "seed" in df_boot.columns else 42
    n_boot_val = int(df_boot["n_bootstrap"].iloc[0]) if not df_boot.empty and "n_bootstrap" in df_boot.columns else 1000
    
    def calculate_metric_on_indices(merged_df, indices, metric_name, model_suffix):
        sub_df = pd.DataFrame({
            "true_grade": merged_df["true_grade" + model_suffix].values[indices],
            "pred_grade": merged_df["pred_grade" + model_suffix].values[indices],
        })
        if "protocol" in merged_df.columns:
            sub_df["protocol"] = merged_df["protocol"].values[indices]
        
        for i in range(4):
            col = f"prob_grade_{i}"
            col_suffix = col + model_suffix
            if col_suffix in merged_df.columns:
                sub_df[col] = merged_df[col_suffix].values[indices]
                
        metrics = calculate_metrics_for_df(sub_df)
        return metrics.get(metric_name, np.nan)
        
    for comp in comparisons:
        name = comp["name"]
        ma = comp["model_a"]
        mb = comp["model_b"]
        
        df_a = df_raw[
            (df_raw["feature_family"] == ma["feature_family"]) &
            (df_raw["classifier_name"] == ma["classifier_name"]) &
            (df_raw["protocol"] == ma["protocol"]) &
            (df_raw["pseudo_set"] == ma["pseudo_set"])
        ]
        df_b = df_raw[
            (df_raw["feature_family"] == mb["feature_family"]) &
            (df_raw["classifier_name"] == mb["classifier_name"]) &
            (df_raw["protocol"] == mb["protocol"]) &
            (df_raw["pseudo_set"] == mb["pseudo_set"])
        ]
        
        if df_a.empty or df_b.empty:
            continue
            
        merge_cols = [col for col in ["case_id", "patient_id", "protocol", "pseudo_set", "fold"] if col in df_a.columns and col in df_b.columns]
        merged = pd.merge(df_a, df_b, on=merge_cols, suffixes=("_a", "_b"))
        if merged.empty:
            continue
            
        patient_ids = merged["patient_id"].to_numpy()
        unique_patients = np.unique(patient_ids)
        n_patients = len(unique_patients)
        
        patient_to_indices = {pid: np.where(patient_ids == pid)[0] for pid in unique_patients}
        
        is_binary = ma["protocol"] == "direct_binary_ge2"
        target_metrics = ["ge2_sens", "ge2_spec", "ge2_auroc", "ge2_auprc", "ge2_f1"] if is_binary else ["qwk", "macro_f1", "mae", "accuracy"]
        
        for metric in target_metrics:
            indices_full = np.arange(len(merged))
            raw_metric_a = calculate_metric_on_indices(merged, indices_full, metric, "_a")
            raw_metric_b = calculate_metric_on_indices(merged, indices_full, metric, "_b")
            
            if pd.isna(raw_metric_a) or pd.isna(raw_metric_b):
                continue
                
            delta_pe = raw_metric_b - raw_metric_a
            
            rng = np.random.default_rng(seed_val)
            deltas = []
            for b_idx in range(n_boot_val):
                resampled_pids = rng.choice(unique_patients, size=n_patients, replace=True)
                resampled_idxs = [patient_to_indices[pid] for pid in resampled_pids if pid in patient_to_indices]
                if resampled_idxs:
                    idx = np.concatenate(resampled_idxs)
                    val_a = calculate_metric_on_indices(merged, idx, metric, "_a")
                    val_b = calculate_metric_on_indices(merged, idx, metric, "_b")
                    deltas.append(val_b - val_a)
                    
            if deltas:
                deltas = np.array(deltas)
                delta_low = np.percentile(deltas, 2.5)
                delta_high = np.percentile(deltas, 97.5)
                
                if delta_pe >= 0:
                    p_one = float(np.sum(deltas <= 0) / len(deltas))
                else:
                    p_one = float(np.sum(deltas >= 0) / len(deltas))
                p_two = float(np.sum(np.abs(deltas) >= np.abs(delta_pe)) / len(deltas))
                
                delta_rows.append({
                    "comparison_name": name,
                    "baseline_model_name": ma["feature_family"],
                    "tested_model_name": mb["feature_family"],
                    "protocol": ma["protocol"],
                    "classifier_name": mb["classifier_name"],
                    "pseudo_set": ma["pseudo_set"],
                    "metric": metric,
                    "baseline_estimate": raw_metric_a,
                    "tested_estimate": raw_metric_b,
                    "delta_tested_minus_baseline": delta_pe,
                    "ci95_low": delta_low,
                    "ci95_high": delta_high,
                    "one_sided_p_value": p_one,
                    "two_sided_p_value": p_two,
                    "n_bootstrap": len(deltas),
                    "bootstrap_unit": "patient_id",
                    "seed": seed_val
                })
                
    if delta_rows:
        df_deltas = pd.DataFrame(delta_rows)
        df_deltas.to_csv(output_path, index=False)
        print(f"Saved paired delta comparisons to: {output_path}")

def run_clinical_error_analysis(df: pd.DataFrame, output_path: Path) -> None:
    # Build a long table detailing clinical errors for Grade >= 2
    error_rows = []
    
    group_cols = ["protocol", "model_name", "feature_family", "classifier_name", "pseudo_set"]
    group_cols = [c for c in group_cols if c in df.columns]
    
    for keys, sub_df in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        combo_info = dict(zip(group_cols, keys))
        
        is_binary = False
        if "protocol" in combo_info:
            if combo_info["protocol"] == "direct_binary_ge2":
                is_binary = True
                
        # Grab probabilities
        prob_cols = [f"prob_grade_{i}" for i in range(4)]
        if all(col in sub_df.columns for col in prob_cols):
            prob_arr = sub_df[prob_cols].to_numpy(dtype=float)
            if is_binary:
                y_score = prob_arr[:, 1]
            else:
                y_score = prob_arr[:, 2] + prob_arr[:, 3]
        else:
            y_score = [np.nan] * len(sub_df)
            
        for (_, row), pr_score in zip(sub_df.iterrows(), y_score):
            yt = int(row["true_grade"])
            yp = int(row["pred_grade"])
            
            yt_ge2 = (yt == 1) if is_binary else (yt >= 2)
            yp_ge2 = (yp == 1) if is_binary else (yp >= 2)
            
            err_type = "unknown"
            if yt_ge2 and not yp_ge2:
                err_type = "true_ge2_pred_ge01_false_negative"
            elif not yt_ge2 and yp_ge2:
                err_type = "true_ge01_pred_ge2_false_positive"
            elif yt_ge2 and yp_ge2:
                err_type = "correct_ge2"
            else:
                err_type = "correct_ge01"
                
            error_rows.append({
                **combo_info,
                "case_id": row["case_id"],
                "patient_id": row["patient_id"],
                "vertebra_level": row.get("vertebra_level", ""),
                "region": row.get("region", ""),
                "true_original_grade": int(row.get("true_original_grade", yt)),
                "true_grade": yt,
                "pred_grade": yp,
                "prob_ge2": pr_score,
                "error_type": err_type
            })
            
    df_errors = pd.DataFrame(error_rows)
    df_errors.to_csv(output_path, index=False)
    print(f"Saved clinical error analysis to: {output_path}")

def generate_visualizations_sources(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    
    group_cols = ["protocol", "model_name", "feature_family", "classifier_name", "pseudo_set"]
    group_cols = [c for c in group_cols if c in df.columns]
    
    # 1. Confusion matrices source long
    cm_rows = []
    for keys, sub_df in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        combo_info = dict(zip(group_cols, keys))
        
        is_binary = combo_info.get("protocol") == "direct_binary_ge2"
        labels = [0, 1] if is_binary else [0, 1, 2, 3]
        
        y_true = sub_df["true_grade"].to_numpy().astype(int)
        y_pred = sub_df["pred_grade"].to_numpy().astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        for i, t in enumerate(labels):
            total_t = np.sum(cm[i, :])
            for j, p in enumerate(labels):
                count = cm[i, j]
                frac = float(count) / total_t if total_t else 0.0
                cm_rows.append({
                    **combo_info,
                    "true_grade": t,
                    "pred_grade": p,
                    "count": int(count),
                    "row_fraction": frac
                })
    pd.DataFrame(cm_rows).to_csv(output_dir / "confusion_matrix_source_long.csv", index=False)
    
    # 2. Precision-Recall curve source for G2+
    pr_rows = []
    for keys, sub_df in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        combo_info = dict(zip(group_cols, keys))
        
        is_binary = combo_info.get("protocol") == "direct_binary_ge2"
        y_true = sub_df["true_grade"].to_numpy().astype(int)
        prob_cols = [f"prob_grade_{i}" for i in range(4)]
        if all(col in sub_df.columns for col in prob_cols):
            y_prob = sub_df[prob_cols].to_numpy(dtype=float)
            if is_binary:
                y_score2 = y_prob[:, 1]
                yt_ge2 = y_true
            else:
                y_score2 = y_prob[:, 2] + y_prob[:, 3]
                yt_ge2 = (y_true >= 2).astype(int)
            
            if len(np.unique(yt_ge2)) == 2 and not np.isnan(y_score2).all():
                precision, recall, thresholds = precision_recall_curve(yt_ge2, y_score2)
                for i, th in enumerate(thresholds):
                    yp_th = (y_score2 >= th).astype(int)
                    tn, fp, fn, tp = confusion_matrix(yt_ge2, yp_th, labels=[0, 1]).ravel()
                    
                    p_val = precision[i]
                    r_val = recall[i]
                    f1_val = 2 * (p_val * r_val) / (p_val + r_val) if (p_val + r_val) else 0.0
                    
                    pr_rows.append({
                        "analysis": output_dir.parent.name,
                        **combo_info,
                        "threshold": float(th),
                        "precision": float(p_val),
                        "recall": float(r_val),
                        "f1": float(f1_val),
                        "n_pred_positive": int(tp + fp),
                        "n_true_positive": int(tp),
                        "n_false_positive": int(fp),
                        "n_false_negative": int(fn)
                    })
    if pr_rows:
        pd.DataFrame(pr_rows).to_csv(output_dir / "pr_curve_ge2_source.csv", index=False)
    print(f"Saved figures' Long-form source CSVs under: {output_dir}")

def verify_hard_gates(local_runs_dir: Path) -> bool:
    print("\nAuditing Patient-Overlap hard validation gates...")
    overlap_paths = list(local_runs_dir.glob("fold_*/00_audit/patient_overlap_report.csv"))
    leakage_paths = list(local_runs_dir.glob("fold_*/04_evaluation/leakage_audit.csv"))
    
    failures = 0
    if overlap_paths:
        for op in overlap_paths:
            df_op = pd.read_csv(op)
            if not df_op.empty:
                overlap_rows = df_op[df_op["status"].astype(str) != "ok"]
                if not overlap_rows.empty:
                    print(f"  [GATE FAILURE] Patient overlap found in fold audit: {op}")
                    print(overlap_rows.to_string())
                    failures += 1
                    
    if leakage_paths:
        for lp in leakage_paths:
            df_lp = pd.read_csv(lp)
            if not df_lp.empty:
                overlap_rows = df_lp[df_lp["overlapping_patients_count"] > 0]
                if not overlap_rows.empty:
                    print(f"  [GATE FAILURE] Patient overlap found in fold leakage audit: {lp}")
                    print(overlap_rows.to_string())
                    failures += 1
                    
    if failures == 0 and (overlap_paths or leakage_paths):
        print("  [GATE PASS] All patient overlap audits have 'ok' status across folds. hard-gate cleared!")
        return True
    elif not overlap_paths and not leakage_paths:
        print("  [WARNING] No patient_overlap_report.csv or leakage_audit.csv files found. Skipping gate check.")
        return True
    return False

def main() -> int:
    parser = argparse.ArgumentParser(description="Pool foldlocal predictions and execute the paper1 final evaluation plan.")
    parser.add_argument("--runs_dir", required=True, help="Path to the runs_YYYYMMDD_HHMMSS directory containing Paper1FoldLocalRuns.")
    parser.add_argument("--n_bootstrap", type=int, default=1000, help="Number of bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--baseline_family", default="original_healthivert_rhlv_svm", help="Feature family to use as baseline comparison.")
    parser.add_argument("--zs_dir", default=None, help="Path to the zero-shot outputs directory. Only run zero-shot analysis if provided.")
    parser.add_argument("--config", default=None, help="Path to the vertebra config JSON containing labels.")
    args = parser.parse_args()
    
    runs_dir = Path(args.runs_dir)
    if not runs_dir.exists():
        print(f"Error: Runs directory '{runs_dir}' does not exist.")
        return 1
        
    local_runs_dir = runs_dir / "Paper1FoldLocalRuns"
    oof_runs_dir = runs_dir / "Paper1OutOfFoldRuns"
    
    # ── Hard Audits Gate Verification ──
    gate_ok = verify_hard_gates(local_runs_dir)
    if not gate_ok:
        raise ValueError("CRITICAL: Hard evaluation gates failed due to patient overlap/leakage! Review overlap/leakage logs.")
        
    final_eval_dir = runs_dir / "final_evaluation"
    final_eval_dir.mkdir(parents=True, exist_ok=True)
    
    # ── 1. Primary Clinical Pipeline Analysis: Fold-Local end-to-end ──
    print("\n" + "="*80)
    print("ANALYSIS 1: Primary Clinical Pipeline Fold-Local end-to-end")
    print("="*80)
    
    fold_dirs = sorted(local_runs_dir.glob("fold_*"))
    fold_dfs = []
    for fdir in fold_dirs:
        fold_idx = int(fdir.name.replace("fold_", ""))
        for fn in ["predictions_holdout_trainval_test.csv", "predictions_direct_binary_ge2.csv"]:
            pred_path = fdir / "04_evaluation" / fn
            if pred_path.exists():
                df_pred = pd.read_csv(pred_path)
                if not df_pred.empty:
                    df_pred["fold"] = fold_idx
                    if "patient_id" not in df_pred.columns:
                        df_pred["patient_id"] = df_pred["case_id"].apply(patient_id)
                    fold_dfs.append(df_pred)
                
    if fold_dfs:
        df_pooled = pd.concat(fold_dfs, ignore_index=True)
        # Standardize true_grade as int
        df_pooled["true_grade"] = df_pooled["true_grade"].astype(int)
        df_pooled["pred_grade"] = df_pooled["pred_grade"].astype(int)
        df_pooled["patient_id"] = df_pooled["patient_id"].astype(str)
        
        out_pool_dir = final_eval_dir / "foldlocal_end_to_end"
        out_pool_dir.mkdir(parents=True, exist_ok=True)
        
        pooled_csv = out_pool_dir / "predictions_pooled_holdout_trainval_test.csv"
        df_pooled.to_csv(pooled_csv, index=False)
        print(f"Pooled {len(fold_dfs)} fold predictions to: {pooled_csv}")
        
        # Compute Patient-level Bootstrap CIs
        df_boot_local = run_patient_level_bootstrapping(
            df_pooled, args.n_bootstrap, args.seed,
            out_pool_dir / "performance_4class_patient_bootstrap_ci.csv",
            out_pool_dir / "performance_ge2_patient_bootstrap_ci.csv"
        )
        
        # Pairwise comparative deltas
        compute_pairwise_comparisons(
            df_boot_local, df_pooled, args.baseline_family,
            out_pool_dir / "paired_delta_vs_baseline_patient_bootstrap_ci.csv"
        )
        
        # Region subgroup analysis
        if "region" in df_pooled.columns:
            print("Running Region Subgroup Analysis (Thoracic vs Lumbar)...")
            run_patient_level_bootstrapping(
                df_pooled, args.n_bootstrap, args.seed,
                out_pool_dir / "performance_by_region_4class_patient_bootstrap_ci.csv",
                out_pool_dir / "performance_by_region_ge2_patient_bootstrap_ci.csv",
                is_region_subgroup=True,
                group_extra=["region"]
            )
            
        # Clinical error analysis
        run_clinical_error_analysis(df_pooled, out_pool_dir / "ge2_error_analysis.csv")
        
        # Long-form source CSVs for visual reports
        fig_dir = runs_dir / "05_figures"
        generate_visualizations_sources(df_pooled, fig_dir / "foldlocal_end_to_end")
    else:
        print("  [ERROR] No fold-local predictions CSVs found. Skipping Analysis 1.")
        
    # ── 2. Robustness Analysis: Predefined CV on Out-Of-Fold Features ──
    print("\n" + "="*80)
    print("ANALYSIS 2: Out-of-Fold Predefined CV Robustness Analysis")
    print("="*80)
    
    oof_dfs = []
    for fn in ["predictions_predefined_cv5.csv", "predictions_direct_binary_ge2.csv"]:
        oof_pred_path = oof_runs_dir / "04_evaluation" / fn
        if oof_pred_path.exists():
            df_pred = pd.read_csv(oof_pred_path)
            if not df_pred.empty:
                if "patient_id" not in df_pred.columns:
                    df_pred["patient_id"] = df_pred["case_id"].apply(patient_id)
                oof_dfs.append(df_pred)
                
    if oof_dfs:
        df_oof = pd.concat(oof_dfs, ignore_index=True)
        df_oof["true_grade"] = df_oof["true_grade"].astype(int)
        df_oof["pred_grade"] = df_oof["pred_grade"].astype(int)
        df_oof["patient_id"] = df_oof["patient_id"].astype(str)
        
        out_oof_dir = final_eval_dir / "oof_feature_cv"
        out_oof_dir.mkdir(parents=True, exist_ok=True)
        
        for prot_name in df_oof["protocol"].unique():
            df_sub = df_oof[df_oof["protocol"] == prot_name]
            df_sub.to_csv(out_oof_dir / f"predictions_{prot_name}.csv", index=False)
        print(f"Copied predefined CV predictions to: {out_oof_dir}")
        
        # Compute Patient-level Bootstrap CIs
        df_boot_oof = run_patient_level_bootstrapping(
            df_oof, args.n_bootstrap, args.seed,
            out_oof_dir / "performance_4class_patient_bootstrap_ci.csv",
            out_oof_dir / "performance_ge2_patient_bootstrap_ci.csv"
        )
        
        # Pairwise comparative deltas
        compute_pairwise_comparisons(
            df_boot_oof, df_oof, args.baseline_family,
            out_oof_dir / "paired_delta_vs_baseline_patient_bootstrap_ci.csv"
        )
        
        # Subgroup analysis
        if "region" in df_oof.columns:
            run_patient_level_bootstrapping(
                df_oof, args.n_bootstrap, args.seed,
                out_oof_dir / "performance_by_region_4class_patient_bootstrap_ci.csv",
                out_oof_dir / "performance_by_region_ge2_patient_bootstrap_ci.csv",
                is_region_subgroup=True,
                group_extra=["region"]
            )
            
        # Clinical error analysis
        run_clinical_error_analysis(df_oof, out_oof_dir / "ge2_error_analysis.csv")
        
        # Visual long-form sources
        generate_visualizations_sources(df_oof, fig_dir / "oof_feature_cv")
    else:
        print("  [ERROR] Out-of-fold predefined CV predictions CSV not found. Skipping Analysis 2.")
        
    # ── 3. Generalization Analysis: Zero-Shot External Evaluation ──
    print("\n" + "="*80)
    print("ANALYSIS 3: Zero-Shot External Evaluation on VerSe-all")
    print("="*80)
    
    if args.zs_dir and args.config:
        zs_root = Path(args.zs_dir)
        config_json = Path(args.config)
        if zs_root.exists() and config_json.exists():
            import json
            out_zs_dir = final_eval_dir / "zeroshot_external"
            out_zs_dir.mkdir(parents=True, exist_ok=True)
            
            # Build vertebra metadata mapping (region, vertebra_level)
            case_metadata = {}
            try:
                with open(config_json, "r") as f:
                    config_data = json.load(f)
                for split_name, items in config_data.items():
                    if isinstance(items, dict):
                        for case_id, info in items.items():
                            if isinstance(info, dict):
                                case_metadata[case_id] = {
                                    "region": info.get("region", ""),
                                    "vertebra_level": info.get("vertebra_level", "")
                                }
                            else:
                                try:
                                    level_num = int(case_id.split("_")[-1])
                                    region = "thoracic" if 8 <= level_num <= 19 else ("lumbar" if 20 <= level_num <= 25 else "other")
                                    case_metadata[case_id] = {
                                        "region": region,
                                        "vertebra_level": f"L{level_num-19}" if level_num >= 20 else f"T{level_num-7}"
                                    }
                                except Exception:
                                    pass
            except Exception as e:
                print(f"Error reading vertebra metadata config: {e}")
                
            # Strategies and files
            strategies = ["gan_only_target", "gan_target_first", "gan_two_stage", "gan_dtr", "gan_crr", "gan_nir"]
            methods_map = {
                "original_healthivert": ("original_healthivert_rhlv_svm", "original_healthivert_rhlv_svm_legacy_linear_svc_balanced", "legacy_linear_svc_balanced"),
                "real_height_plus_original_healthivert": ("real_height_plus_original_healthivert", "real_height_plus_original_healthivert_legacy_linear_svc_balanced", "legacy_linear_svc_balanced"),
                "original_noscale": ("original_noscale_rhlv_svm", "original_noscale_rhlv_svm_legacy_linear_svc_balanced", "legacy_linear_svc_balanced"),
                "discrete_optimized": ("optimized_rhlv_svm", "optimized_rhlv_svm_legacy_linear_svc_balanced", "legacy_linear_svc_balanced"),
                "legacy_rhlv": ("legacy_rhlv_svm", "legacy_rhlv_svm_legacy_linear_svc_balanced", "legacy_linear_svc_balanced"),
                "robust_lr": ("robust_lr_rhlv_svm", "robust_lr_rhlv_svm_legacy_linear_svc_balanced", "legacy_linear_svc_balanced"),
                "legacy_aux": ("legacy_aux_rhlv_svm", "legacy_aux_rhlv_svm_legacy_linear_svc_balanced", "legacy_linear_svc_balanced"),
                "legacy_aux_logistic": ("legacy_aux_rhlv_svm", "legacy_aux_rhlv_svm_logistic_regression_balanced", "logistic_regression_balanced"),
                "legacy_scalefree_hgb": ("legacy_rhlv_svm", "legacy_rhlv_svm_hist_gradient_boosting", "hist_gradient_boosting"),
                "legacy_aux_hgb": ("legacy_aux_rhlv_svm", "legacy_aux_rhlv_svm_hist_gradient_boosting", "hist_gradient_boosting"),
                "continuous_ghl": ("continuous_ghl", "continuous_ghl_linear_svm_balanced", "linear_svm_balanced"),
                "seg_residual": ("seg_residual", "seg_residual_linear_svm_balanced", "linear_svm_balanced"),
                "grid_ghl": ("grid_ghl", "grid_ghl_linear_svm_balanced", "linear_svm_balanced"),
                "grid_ghl_and_discrete_optimized": ("grid_ghl_and_discrete_optimized", "grid_ghl_and_discrete_optimized_linear_svm_balanced", "linear_svm_balanced"),
                "all_pseudo_features": ("all_pseudo_features", "all_pseudo_features_linear_svm_balanced", "linear_svm_balanced")
            }
            
            zs_dfs = []
            for strat in strategies:
                strat_dir = zs_root / strat
                if not strat_dir.exists():
                    continue
                for m_key, (ff, model, clf) in methods_map.items():
                    pred_file = strat_dir / f"{m_key}_predictions_val.csv"
                    if pred_file.exists():
                        df_zs_m = pd.read_csv(pred_file)
                        if not df_zs_m.empty:
                            # Rename columns to canonical format
                            df_zs_m = df_zs_m.rename(columns={
                                "Vertebra": "case_id",
                                "Patient": "patient_id",
                                "Grade": "true_grade",
                                "Predicted": "pred_grade",
                                "Split": "split"
                            })
                            
                            df_zs_m["feature_family"] = ff
                            df_zs_m["model_name"] = model
                            df_zs_m["classifier_name"] = clf
                            df_zs_m["pseudo_set"] = strat
                            df_zs_m["protocol"] = "zeroshot"
                            df_zs_m["dataset_variant"] = "verse_all"
                            df_zs_m["is_primary"] = (ff == "optimized_rhlv_svm")
                            df_zs_m["fold"] = 0
                            
                            # Apply metadata from case_metadata lookup
                            df_zs_m["region"] = df_zs_m["case_id"].apply(lambda x: case_metadata.get(x, {}).get("region", ""))
                            df_zs_m["vertebra_level"] = df_zs_m["case_id"].apply(lambda x: case_metadata.get(x, {}).get("vertebra_level", ""))
                            
                            zs_dfs.append(df_zs_m)
                            
            if zs_dfs:
                df_zs_pooled = pd.concat(zs_dfs, ignore_index=True)
                df_zs_pooled["true_grade"] = df_zs_pooled["true_grade"].astype(int)
                df_zs_pooled["pred_grade"] = df_zs_pooled["pred_grade"].astype(int)
                df_zs_pooled["patient_id"] = df_zs_pooled["patient_id"].astype(str)
                
                zs_pooled_csv = out_zs_dir / "predictions_zeroshot.csv"
                df_zs_pooled.to_csv(zs_pooled_csv, index=False)
                print(f"Pooled zero-shot predictions to: {zs_pooled_csv}")
                
                # Compute Patient-level Bootstrap CIs
                df_boot_zs = run_patient_level_bootstrapping(
                    df_zs_pooled, args.n_bootstrap, args.seed,
                    out_zs_dir / "performance_4class_patient_bootstrap_ci.csv",
                    out_zs_dir / "performance_ge2_patient_bootstrap_ci.csv"
                )
                
                # Pairwise comparative deltas
                compute_pairwise_comparisons(
                    df_boot_zs, df_zs_pooled, args.baseline_family,
                    out_zs_dir / "paired_delta_vs_baseline_patient_bootstrap_ci.csv"
                )
                
                # Subgroup analysis
                if "region" in df_zs_pooled.columns:
                    run_patient_level_bootstrapping(
                        df_zs_pooled, args.n_bootstrap, args.seed,
                        out_zs_dir / "performance_by_region_4class_patient_bootstrap_ci.csv",
                        out_zs_dir / "performance_by_region_ge2_patient_bootstrap_ci.csv",
                        is_region_subgroup=True,
                        group_extra=["region"]
                    )
                    
                # Clinical error analysis
                run_clinical_error_analysis(df_zs_pooled, out_zs_dir / "ge2_error_analysis.csv")
                
                # Visual long-form sources
                generate_visualizations_sources(df_zs_pooled, fig_dir / "zeroshot_external")
            else:
                print("  [ERROR] No zero-shot predictions CSVs found. Skipping Analysis 3.")
        else:
            print("  [ERROR] Zero-shot directory or config file not found. Skipping Analysis 3.")
        
    print("\n" + "="*80)
    print("FINISHED ALL MANUSCRIPT REPORTS AGGREGATIONS SUCCESSFULLY!")
    print(f"Saved complete manuscript tables & bootstrap CIs under: {final_eval_dir}")
    print("="*80 + "\n")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
