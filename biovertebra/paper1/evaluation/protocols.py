from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from biovertebra.evaluation.schema import canonicalize_prediction_table
from biovertebra.core.records import patient_id
from biovertebra.paper1.data.manifest import build_manifest

from .classifiers import build_classifier, genant_rule_predict, predict_with_scores
from .metrics import compute_metrics
from .paired import default_paired_comparisons, paired_comparison


def _feature_columns(df: pd.DataFrame, requested: list[str]) -> list[str]:
    out = []
    for col in requested:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().any():
                out.append(col)
    return out


def _score_columns(probs: np.ndarray | None, n: int) -> dict:
    out = {}
    for cls in range(4):
        out[f"prob_grade_{cls}"] = probs[:, cls] if probs is not None else np.full(n, np.nan)
    return out


def _fallback_predict(train: pd.DataFrame, test: pd.DataFrame, binary: bool = False) -> tuple[np.ndarray, np.ndarray]:
    if binary:
        y_train = (train["true_grade"] >= 2).astype(int) if not train.empty else pd.Series([0])
        cls = int(y_train.mode().iloc[0])
    else:
        cls = int(train["true_grade"].mode().iloc[0]) if not train.empty else 0
    pred = np.full(len(test), cls, dtype=int)
    probs = np.zeros((len(test), 4), dtype=float)
    probs[:, cls] = 1.0
    return pred, probs


def _prediction_frame(
    test: pd.DataFrame,
    pred: np.ndarray,
    probs: np.ndarray | None,
    *,
    protocol: str,
    feature_family: str,
    classifier_name: str,
    pseudo_set: str,
    is_primary: bool,
) -> pd.DataFrame:
    cols = ["case_id", "patient_id", "vertebra_level", "region", "split", "fold_all", "true_grade"]
    if "dataset_variant" in test.columns:
        cols.insert(0, "dataset_variant")
    out = test[cols].copy()
    out["true_original_grade"] = out["true_grade"].copy()
    if protocol == "direct_binary_ge2":
        out["true_grade"] = (out["true_grade"] >= 2).astype(int)
    out = out.rename(columns={"fold_all": "fold"})
    out["pred_grade"] = pred.astype(int)
    for key, value in _score_columns(probs, len(out)).items():
        out[key] = value
    out["protocol"] = protocol
    out["label_policy"] = "configured"
    out["model_name"] = f"{feature_family}_{classifier_name}"
    out["feature_family"] = feature_family
    out["classifier_name"] = classifier_name
    out["pseudo_set"] = pseudo_set
    out["is_primary"] = bool(is_primary)
    return canonicalize_prediction_table(out)


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric: str, n_bootstrap: int, seed: int) -> tuple[float, float]:
    if n_bootstrap <= 0 or len(y_true) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, len(y_true), len(y_true))
        values.append(float(compute_metrics(y_true[idx], y_pred[idx]).get(metric, np.nan)))
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def compute_metrics_for_protocol(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None, protocol: str) -> dict:
    if protocol == "direct_binary_ge2":
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        
        denom_spec = tn + fp
        spec = float(tn / denom_spec) if denom_spec > 0 else 0.0
        
        denom_npv = tn + fn
        npv = float(tn / denom_npv) if denom_npv > 0 else 0.0
        
        acc = float(np.mean(y_true == y_pred))
        
        out = {
            "n": len(y_true),
            "accuracy": acc,
            "f1": float(f1),
            "sensitivity": float(recall),
            "specificity": spec,
            "ppv": float(precision),
            "npv": npv,
        }
        
        if scores is not None and scores.shape[1] > 1 and len(np.unique(y_true)) == 2:
            from sklearn.metrics import roc_auc_score, average_precision_score
            try:
                out["auroc"] = float(roc_auc_score(y_true, scores[:, 1]))
                out["auprc"] = float(average_precision_score(y_true, scores[:, 1]))
            except Exception:
                out["auroc"] = np.nan
                out["auprc"] = np.nan
        else:
            out["auroc"] = np.nan
            out["auprc"] = np.nan
        return out
    else:
        return compute_metrics(y_true, y_pred, scores)


def _patient_bootstrap_ci(
    group_df: pd.DataFrame,
    metric: str,
    protocol: str,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float]:
    if n_bootstrap <= 0 or len(group_df) < 2:
        return np.nan, np.nan
        
    rng = np.random.default_rng(seed)
    
    patient_ids = group_df["patient_id"].to_numpy()
    unique_patients = np.unique(patient_ids)
    n_patients = len(unique_patients)
    if n_patients == 0:
        return np.nan, np.nan
        
    patient_to_indices = {pid: np.where(patient_ids == pid)[0] for pid in unique_patients}
    
    values = []
    y_true_all = group_df["true_grade"].astype(int).to_numpy()
    y_pred_all = group_df["pred_grade"].astype(int).to_numpy()
    score_cols = [f"prob_grade_{i}" for i in range(4)]
    has_scores = all(col in group_df.columns for col in score_cols)
    scores_all = group_df[score_cols].to_numpy(dtype=float) if has_scores else None
    
    for _ in range(int(n_bootstrap)):
        sampled_pids = rng.choice(unique_patients, size=n_patients, replace=True)
        indices_list = [patient_to_indices[pid] for pid in sampled_pids]
        if not indices_list:
            continue
        idx = np.concatenate(indices_list)
        
        sub_y_true = y_true_all[idx]
        sub_y_pred = y_pred_all[idx]
        sub_scores = scores_all[idx] if scores_all is not None else None
        
        m_val = compute_metrics_for_protocol(sub_y_true, sub_y_pred, sub_scores, protocol).get(metric, np.nan)
        values.append(float(m_val) if m_val is not None else np.nan)
        
    return float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))


def _metric_groups(
    predictions: pd.DataFrame,
    extra_cols: list[str] | None = None,
    *,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    rows = []
    group_cols = ["protocol", "model_name", "feature_family", "classifier_name", "pseudo_set", "is_primary"]
    if "dataset_variant" in predictions.columns:
        group_cols.insert(0, "dataset_variant")
    for col in extra_cols or []:
        if col in predictions.columns and col not in group_cols:
            group_cols.append(col)
    for keys, group in predictions.groupby(group_cols, dropna=False):
        if len(group) == 0:
            continue
        score_cols = [f"prob_grade_{i}" for i in range(4)]
        scores = group[score_cols].to_numpy(dtype=float) if all(col in group for col in score_cols) else None
        if scores is not None and np.isnan(scores).all():
            scores = None
        y_true = group["true_grade"].astype(int).to_numpy()
        y_pred = group["pred_grade"].astype(int).to_numpy()
        
        group_protocol = dict(zip(group_cols, keys)).get("protocol", "predefined_cv5")
        metrics = compute_metrics_for_protocol(y_true, y_pred, scores, group_protocol)
        
        if group_protocol == "direct_binary_ge2":
            ci_metrics = ("accuracy", "f1", "sensitivity", "specificity", "ppv", "npv", "auroc", "auprc")
        else:
            ci_metrics = ("qwk", "macro_f1", "balanced_accuracy", "mae", "within_1_accuracy")
            
        for metric in ci_metrics:
            low, high = _patient_bootstrap_ci(group, metric, group_protocol, n_bootstrap, seed)
            metrics[f"{metric}_ci95_low"] = low
            metrics[f"{metric}_ci95_high"] = high
            
        row = dict(zip(group_cols, keys))
        row.update(metrics)
        row["low_support"] = bool(len(group) < 5)
        rows.append(row)
    return pd.DataFrame(rows)


def _grade_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["dataset_variant", "protocol", "model_name", "feature_family", "classifier_name", "pseudo_set", "is_primary"]
    group_cols = [col for col in group_cols if col in predictions.columns]
    for keys, group in predictions.groupby(group_cols, dropna=False):
        base = dict(zip(group_cols, keys))
        protocol_val = base.get("protocol")
        labels = [0, 1] if protocol_val == "direct_binary_ge2" else [0, 1, 2, 3]
        
        y_true = group["true_grade"].astype(int).to_numpy()
        y_pred = group["pred_grade"].astype(int).to_numpy()
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
        for i, grade in enumerate(labels):
            rows.append(
                {
                    **base,
                    "grade": grade,
                    "precision": float(precision[i]),
                    "recall": float(recall[i]),
                    "f1": float(f1[i]),
                    "support": int(support[i]),
                    "low_support": bool(support[i] < 5),
                }
            )
    return pd.DataFrame(rows)


def compute_multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score, mean_absolute_error
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qwk = cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "mae": float(mae),
        "qwk": float(qwk) if not np.isnan(qwk) else 0.0,
    }


def _task_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["dataset_variant", "protocol", "model_name", "feature_family", "classifier_name", "pseudo_set", "is_primary"]
    group_cols = [col for col in group_cols if col in predictions.columns]
    for keys, group in predictions.groupby(group_cols, dropna=False):
        base = dict(zip(group_cols, keys))
        y_true = group["true_grade"].astype(int).to_numpy()
        y_pred = group["pred_grade"].astype(int).to_numpy()
        protocol_val = base.get("protocol")
        
        if protocol_val == "direct_binary_ge2":
            precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
            
            tn = int(np.sum((y_true == 0) & (y_pred == 0)))
            fp = int(np.sum((y_true == 0) & (y_pred == 1)))
            fn = int(np.sum((y_true == 1) & (y_pred == 0)))
            
            denom_spec = tn + fp
            specificity = float(tn / denom_spec) if denom_spec > 0 else 0.0
            
            denom_npv = tn + fn
            npv = float(tn / denom_npv) if denom_npv > 0 else 0.0
            
            auroc = np.nan
            auprc = np.nan
            if "prob_grade_1" in group.columns:
                prob_pos = group["prob_grade_1"].to_numpy(dtype=float)
                if not np.isnan(prob_pos).all() and len(np.unique(y_true)) == 2:
                    from sklearn.metrics import roc_auc_score, average_precision_score
                    try:
                        auroc = float(roc_auc_score(y_true, prob_pos))
                        auprc = float(average_precision_score(y_true, prob_pos))
                    except Exception:
                        pass
            
            rows.append(
                {
                    **base,
                    "task": "direct_binary_ge2",
                    "n": int(len(group)),
                    "precision": float(precision),
                    "recall": float(recall),
                    "specificity": float(specificity),
                    "ppv": float(precision),
                    "npv": float(npv),
                    "f1": float(f1),
                    "auroc": auroc,
                    "auprc": auprc,
                    "support": int(np.sum(y_true)),
                    "low_support": bool(len(group) < 5),
                }
            )
        else:
            # 1. 4-class Genant: G0, G1, G2, G3
            rows.append({**base, "task": "four_class", **compute_metrics(y_true, y_pred), "low_support": bool(len(group) < 5)})
            
            # 2. No-G1 3-class: G0-G1, G2, G3
            y_true_3cls = np.where(y_true <= 1, 0, np.where(y_true == 2, 1, 2))
            y_pred_3cls = np.where(y_pred <= 1, 0, np.where(y_pred == 2, 1, 2))
            metrics_3cls = compute_multiclass_metrics(y_true_3cls, y_pred_3cls, labels=[0, 1, 2])
            rows.append({**base, "task": "three_class_no_g1", **metrics_3cls, "low_support": bool(len(group) < 5)})
            
            # 3. Binary tasks: fracture_ge1 (G1+), fracture_ge2 (G2+), severe_g3 (G3)
            score_cols = [f"prob_grade_{i}" for i in range(4)]
            has_scores = all(col in group.columns for col in score_cols)
            
            for task, threshold in (("fracture_ge1", 1), ("fracture_ge2", 2), ("severe_g3", 3)):
                true_bin = (y_true >= threshold).astype(int)
                pred_bin = (y_pred >= threshold).astype(int)
                precision, recall, f1, support = precision_recall_fscore_support(true_bin, pred_bin, average="binary", zero_division=0)
                
                tn = int(np.sum((true_bin == 0) & (pred_bin == 0)))
                fp = int(np.sum((true_bin == 0) & (pred_bin == 1)))
                denom_spec = tn + fp
                specificity = float(tn / denom_spec) if denom_spec > 0 else 0.0
                
                fn = int(np.sum((true_bin == 1) & (pred_bin == 0)))
                denom_npv = tn + fn
                npv = float(tn / denom_npv) if denom_npv > 0 else 0.0
                
                auroc = np.nan
                auprc = np.nan
                if has_scores:
                    prob_pos = group[[f"prob_grade_{i}" for i in range(threshold, 4)]].sum(axis=1).to_numpy(dtype=float)
                    if not np.isnan(prob_pos).all() and len(np.unique(true_bin)) == 2:
                        from sklearn.metrics import roc_auc_score, average_precision_score
                        try:
                            auroc = float(roc_auc_score(true_bin, prob_pos))
                            auprc = float(average_precision_score(true_bin, prob_pos))
                        except Exception:
                            pass
                
                rows.append(
                    {
                        **base,
                        "task": task,
                        "n": int(len(group)),
                        "precision": float(precision),
                        "recall": float(recall),
                        "specificity": float(specificity),
                        "ppv": float(precision),
                        "npv": float(npv),
                        "f1": float(f1),
                        "auroc": auroc,
                        "auprc": auprc,
                        "support": int(np.sum(true_bin)),
                        "low_support": bool(len(group) < 5),
                    }
                )
    return pd.DataFrame(rows)


def _classifier_names(eval_cfg: dict, feature_family: str | None = None) -> list[str]:
    per_family = (eval_cfg.get("feature_group_classifiers", {}) or {}).get(str(feature_family or ""))
    if per_family:
        return [str(name) for name in per_family]
    names = [eval_cfg.get("primary_classifier", "linear_svm_balanced")]
    for name in eval_cfg.get("secondary_classifiers", []) or []:
        if name not in names:
            names.append(str(name))
    return names


def _genant_feature(df: pd.DataFrame, eval_cfg: dict) -> str | None:
    candidates = (eval_cfg.get("genant_rule", {}) or {}).get(
        "feature_candidates",
        ["endplate_rhlv_max", "central_rhlv_max", "focal_rhlv_max"],
    )
    for col in candidates:
        if col in df.columns and pd.to_numeric(df[col], errors="coerce").notna().any():
            return col
    return None


def _run_classifier(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    classifier_name: str,
    seed: int,
    eval_cfg: dict,
    binary: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    if classifier_name == "genant_rule":
        feature = _genant_feature(test, eval_cfg)
        if feature is None:
            raise ValueError("No configured Genant rule feature is available")
        pred = genant_rule_predict(test[feature], (eval_cfg.get("genant_rule", {}) or {}).get("thresholds"))
        if binary:
            pred = (pred >= 2).astype(int)
        probs = np.zeros((len(test), 4), dtype=float)
        probs[np.arange(len(test)), pred] = 1.0
        return pred, probs
    if train.empty:
        return _fallback_predict(train, test, binary)
    
    y_train = (train["true_grade"] >= 2).astype(int) if binary else train["true_grade"].astype(int)
    if y_train.nunique() < 2:
        return _fallback_predict(train, test, binary)
        
    estimator = build_classifier(classifier_name, seed=seed)
    estimator.fit(train[columns], y_train)
    return predict_with_scores(estimator, test[columns])


def _run_predefined_cv5(df: pd.DataFrame, feature_groups: dict, eval_cfg: dict, seed: int, binary: bool = False) -> pd.DataFrame:
    predictions = []
    primary = eval_cfg.get("primary_classifier", "linear_svm_balanced")
    group_cols = ["dataset_variant", "pseudo_set"] if "dataset_variant" in df.columns else ["pseudo_set"]
    for keys, pseudo_df in df.groupby(group_cols, dropna=False):
        pseudo_set = keys[-1] if isinstance(keys, tuple) else keys
        for family, requested in feature_groups.items():
            if family == "real_height" and str(pseudo_set) != "real_only":
                continue
            if family != "real_height" and str(pseudo_set) == "real_only":
                continue
            columns = _feature_columns(pseudo_df, list(requested))
            classifier_names = _classifier_names(eval_cfg, family)
            if not columns and "genant_rule" not in classifier_names:
                continue
            folds = sorted(int(v) for v in pseudo_df["fold_all"].dropna().unique())
            for classifier_name in classifier_names:
                if classifier_name != "genant_rule" and not columns:
                    continue
                fold_predictions = []
                for fold in folds:
                    train = pseudo_df[pseudo_df["fold_all"] != fold].copy()
                    test = pseudo_df[pseudo_df["fold_all"] == fold].copy()
                    if test.empty:
                        continue
                    try:
                        pred, probs = _run_classifier(train, test, columns, classifier_name, seed, eval_cfg, binary=binary)
                    except ValueError:
                        continue
                    fold_predictions.append(
                        _prediction_frame(
                            test,
                            pred,
                            probs,
                            protocol="direct_binary_ge2" if binary else "predefined_cv5",
                            feature_family=family,
                            classifier_name=classifier_name,
                            pseudo_set=str(pseudo_set),
                            is_primary=classifier_name == primary,
                        )
                    )
                if fold_predictions:
                    predictions.append(pd.concat(fold_predictions, ignore_index=True))
    return pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def _run_holdout_trainval_test(df: pd.DataFrame, feature_groups: dict, eval_cfg: dict, seed: int, binary: bool = False) -> pd.DataFrame:
    predictions = []
    primary = eval_cfg.get("primary_classifier", "linear_svm_balanced")
    holdout = eval_cfg.get("holdout", {}) or {}
    train_splits = {str(v).lower() for v in holdout.get("train_splits", ["train", "val"])}
    test_splits = {str(v).lower() for v in holdout.get("test_splits", ["test"])}
    group_cols = ["dataset_variant", "pseudo_set"] if "dataset_variant" in df.columns else ["pseudo_set"]
    for keys, pseudo_df in df.groupby(group_cols, dropna=False):
        pseudo_set = keys[-1] if isinstance(keys, tuple) else keys
        train_all = pseudo_df[pseudo_df["split"].astype(str).str.lower().isin(train_splits)].copy()
        test_all = pseudo_df[pseudo_df["split"].astype(str).str.lower().isin(test_splits)].copy()
        if test_all.empty:
            continue
        for family, requested in feature_groups.items():
            if family == "real_height" and str(pseudo_set) != "real_only":
                continue
            if family != "real_height" and str(pseudo_set) == "real_only":
                continue
            columns = _feature_columns(pseudo_df, list(requested))
            for classifier_name in _classifier_names(eval_cfg, family):
                if classifier_name != "genant_rule" and not columns:
                    continue
                try:
                    pred, probs = _run_classifier(train_all, test_all, columns, classifier_name, seed, eval_cfg, binary=binary)
                except ValueError:
                    continue
                predictions.append(
                    _prediction_frame(
                        test_all,
                        pred,
                        probs,
                        protocol="direct_binary_ge2" if binary else "holdout_trainval_test",
                        feature_family=family,
                        classifier_name=classifier_name,
                        pseudo_set=str(pseudo_set),
                        is_primary=classifier_name == primary,
                    )
                )
    return pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def _diagnostic_skip(out_dir: Path, protocol: str, reason: str, detail: dict | None = None) -> dict:
    payload = {"status": "skipped", "protocol": protocol, "reason": reason, "detail": detail or {}}
    (out_dir / f"diagnostics_{protocol}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame().to_csv(out_dir / f"predictions_{protocol}.csv", index=False)
    pd.DataFrame([payload]).to_csv(out_dir / f"metrics_{protocol}.csv", index=False)
    return payload


def _write_evaluation_outputs(cfg: dict, out: Path, predictions: pd.DataFrame, protocol: str) -> pd.DataFrame:
    predictions.to_csv(out / f"predictions_{protocol}.csv", index=False)
    eval_cfg = cfg.get("evaluation", {})
    n_bootstrap = int(eval_cfg.get("bootstrap_samples", 0) or 0)
    seed = int(cfg.get("project", {}).get("seed", 42))
    metrics = _metric_groups(predictions, n_bootstrap=n_bootstrap, seed=seed)
    metrics.to_csv(out / f"metrics_{protocol}.csv", index=False)
    _metric_groups(predictions, ["dataset_variant"], n_bootstrap=n_bootstrap, seed=seed).drop_duplicates().to_csv(
        out / f"metrics_by_dataset_variant_{protocol}.csv", index=False
    )
    _metric_groups(predictions, ["region"]).to_csv(out / f"metrics_by_region_{protocol}.csv", index=False)
    _metric_groups(predictions, ["vertebra_level"]).to_csv(out / f"metrics_by_level_{protocol}.csv", index=False)
    _grade_metrics(predictions).to_csv(out / f"metrics_by_grade_{protocol}.csv", index=False)
    _task_metrics(predictions).to_csv(out / f"metrics_by_task_{protocol}.csv", index=False)

    paired_rows = []
    for spec in default_paired_comparisons(cfg):
        spec_metrics = ["accuracy", "f1", "sensitivity", "specificity", "ppv", "npv", "auroc", "auprc"] if protocol == "direct_binary_ge2" else list(spec.get("metrics", ["qwk", "macro_f1", "mae"]))
        paired_rows.append(
            paired_comparison(
                predictions,
                name=spec["name"],
                model_a=spec.get("model_a", {}),
                model_b=spec.get("model_b", {}),
                metrics=spec_metrics,
                n_bootstrap=int(cfg.get("evaluation", {}).get("bootstrap_samples", 0) or 0),
                seed=int(cfg.get("project", {}).get("seed", 42)),
            )
        )
    paired = pd.concat(paired_rows, ignore_index=True) if paired_rows else pd.DataFrame()
    paired.to_csv(out / f"paired_comparisons_{protocol}.csv", index=False)
    return metrics


def _manifest_for_external_predictions(cfg: dict) -> pd.DataFrame:
    manifest_path = Path(cfg["output_root"]) / "00_audit" / "case_manifest.csv"
    if manifest_path.exists():
        return pd.read_csv(manifest_path)
    try:
        return build_manifest(cfg)
    except Exception:
        return pd.DataFrame()


def _assign_or_fill(table: pd.DataFrame, column: str, value) -> None:
    if column in table.columns:
        table[column] = table[column].fillna(value)
    else:
        table[column] = value


def _metadata_columns(manifest: pd.DataFrame) -> list[str]:
    cols = ["dataset_variant", "case_id", "patient_id", "vertebra_level", "region", "split", "fold_all", "true_grade"]
    return [col for col in cols if col in manifest.columns]


def _external_predictions(cfg: dict, protocol: str, out_dir: str | Path | None = None) -> pd.DataFrame:
    specs = [spec for spec in cfg.get("external_predictions", []) or [] if spec.get("enabled", False)]
    diagnostics: list[dict] = []
    if not specs:
        return pd.DataFrame()
    manifest = _manifest_for_external_predictions(cfg)
    if not manifest.empty:
        manifest = manifest[manifest["pseudo_set"].astype(str).eq("real_only")].drop_duplicates(["dataset_variant", "case_id"])
    rows = []
    for spec in specs:
        path = Path(str(spec.get("path", "")))
        name = str(spec.get("name", path.stem if str(path) else "external"))
        if not path.exists():
            diagnostics.append({"name": name, "status": "skipped", "reason": "prediction_file_missing", "path": str(path)})
            continue
        table = pd.read_csv(path)
        if "case_id" not in table.columns or "pred_grade" not in table.columns:
            diagnostics.append({"name": name, "status": "skipped", "reason": "required_columns_missing", "path": str(path)})
            continue

        missing_prob_cols = [col for col in [f"prob_grade_{idx}" for idx in range(4)] if col not in table.columns]
        if missing_prob_cols:
            diagnostics.append({"name": name, "status": "warning", "reason": "missing_probabilities", "columns": missing_prob_cols})
            for col in missing_prob_cols:
                table[col] = np.nan

        if not manifest.empty:
            merge_cols = _metadata_columns(manifest)
            use_variant = "dataset_variant" in table.columns and table["dataset_variant"].notna().any()
            if use_variant:
                merge_keys = ["dataset_variant", "case_id"]
            else:
                duplicate_cases = manifest.groupby("case_id")["dataset_variant"].nunique()
                ambiguous = sorted(duplicate_cases[duplicate_cases > 1].index.astype(str))
                external_cases = set(table["case_id"].astype(str))
                ambiguous = [case_id for case_id in ambiguous if case_id in external_cases]
                if ambiguous:
                    diagnostics.append(
                        {
                            "name": name,
                            "status": "failed",
                            "reason": "duplicate_case_id_across_dataset_variants",
                            "case_ids": ambiguous[:20],
                        }
                    )
                    _write_external_diagnostics(out_dir, protocol, diagnostics)
                    raise ValueError(
                        "External predictions must include dataset_variant because case_id is duplicated across dataset variants: "
                        + ", ".join(ambiguous[:10])
                    )
                merge_keys = ["case_id"]

            table = table.merge(manifest[merge_cols], on=merge_keys, how="left", suffixes=("", "_manifest"))
            for col in ["dataset_variant", "patient_id", "vertebra_level", "region", "split", "fold_all", "true_grade"]:
                alt = f"{col}_manifest"
                if alt in table.columns:
                    table[col] = table[col].fillna(table[alt]) if col in table.columns else table[alt]
                    table = table.drop(columns=[alt])

        missing_metadata = []
        for col in ["true_grade", "patient_id", "vertebra_level", "region", "split", "fold_all"]:
            if col not in table.columns or table[col].isna().any():
                missing_metadata.append(col)
        if missing_metadata:
            diagnostics.append({"name": name, "status": "warning", "reason": "missing_metadata", "columns": missing_metadata})

        if "true_grade" not in table.columns:
            diagnostics.append({"name": name, "status": "skipped", "reason": "true_grade_unavailable"})
            continue
        before = len(table)
        table = table[pd.to_numeric(table["true_grade"], errors="coerce").notna()].copy()
        dropped = before - len(table)
        if dropped:
            diagnostics.append({"name": name, "status": "warning", "reason": "dropped_rows_missing_true_grade", "n_rows": int(dropped)})
        if table.empty:
            continue

        _assign_or_fill(table, "fold", table["fold_all"] if "fold_all" in table.columns else -1)
        _assign_or_fill(table, "protocol", protocol)
        _assign_or_fill(table, "feature_family", spec.get("model_family", "external"))
        _assign_or_fill(table, "classifier_name", name)
        _assign_or_fill(table, "model_name", name)
        table["pseudo_set"] = "external"
        table["is_primary"] = False
        table["label_policy"] = "external_prediction_table"
        rows.append(canonicalize_prediction_table(table))
    _write_external_diagnostics(out_dir, protocol, diagnostics)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _write_external_diagnostics(out_dir: str | Path | None, protocol: str, diagnostics: list[dict]) -> None:
    if out_dir is None:
        return
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"diagnostics": diagnostics}
    (out / f"external_predictions_diagnostics_{protocol}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame(diagnostics).to_csv(out / f"external_predictions_diagnostics_{protocol}.csv", index=False)


def run_evaluation(cfg: dict, out_dir: str | Path, *, protocol: str, allow_skip: bool = False) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    external = _external_predictions(cfg, protocol, out)
    feature_path = Path(cfg["output_root"]) / "03_features" / "measurements.csv"
    if not feature_path.exists():
        if not external.empty:
            metrics = _write_evaluation_outputs(cfg, out, external, protocol)
            output_files = [str(path) for path in out.glob(f"*_{protocol}.csv")]
            output_files.extend([str(out / f"predictions_{protocol}.csv"), str(out / f"metrics_{protocol}.csv")])
            return {
                "status": "completed",
                "protocol": protocol,
                "n_predictions": int(len(external)),
                "n_metric_rows": int(len(metrics)),
                "output_files": sorted(set(output_files)),
            }
        elif allow_skip:
            return _diagnostic_skip(out, protocol, "feature_table_missing", {"path": str(feature_path)})
        raise FileNotFoundError(f"Feature table missing: {feature_path}")
    df = pd.read_csv(feature_path)
    if df.empty:
        if not external.empty:
            metrics = _write_evaluation_outputs(cfg, out, external, protocol)
            output_files = [str(path) for path in out.glob(f"*_{protocol}.csv")]
            output_files.extend([str(out / f"predictions_{protocol}.csv"), str(out / f"metrics_{protocol}.csv")])
            return {
                "status": "completed",
                "protocol": protocol,
                "n_predictions": int(len(external)),
                "n_metric_rows": int(len(metrics)),
                "output_files": sorted(set(output_files)),
            }
        elif allow_skip:
            return _diagnostic_skip(out, protocol, "feature_table_empty", {"path": str(feature_path)})
        raise ValueError(f"Feature table is empty: {feature_path}")

    eval_cfg = cfg.get("evaluation", {})
    audit_leakage(df, protocol, eval_cfg, out)

    feature_groups = eval_cfg.get("feature_groups", {})
    seed = int(cfg.get("project", {}).get("seed", 42))
    if protocol == "predefined_cv5":
        predictions = _run_predefined_cv5(df, feature_groups, eval_cfg, seed, binary=False)
    elif protocol == "direct_binary_ge2":
        if eval_cfg.get("primary_protocol") == "holdout_trainval_test":
            predictions = _run_holdout_trainval_test(df, feature_groups, eval_cfg, seed, binary=True)
        else:
            predictions = _run_predefined_cv5(df, feature_groups, eval_cfg, seed, binary=True)
    elif protocol == "holdout_trainval_test":
        predictions = _run_holdout_trainval_test(df, feature_groups, eval_cfg, seed, binary=False)
    else:
        if allow_skip:
            return _diagnostic_skip(out, protocol, "protocol_not_implemented")
        raise ValueError(f"Protocol not implemented: {protocol}")
    if predictions.empty and external.empty:
        if allow_skip:
            return _diagnostic_skip(out, protocol, "no_predictions_generated")
        raise ValueError("No predictions generated; check feature_groups, classifiers, and measurements columns")
    if not external.empty:
        predictions = pd.concat([predictions, external], ignore_index=True)

    metrics = _write_evaluation_outputs(cfg, out, predictions, protocol)
    output_files = [str(path) for path in out.glob(f"*_{protocol}.csv")]
    output_files.extend([str(out / f"predictions_{protocol}.csv"), str(out / f"metrics_{protocol}.csv")])
    return {
        "status": "completed",
        "protocol": protocol,
        "n_predictions": int(len(predictions)),
        "n_metric_rows": int(len(metrics)),
        "output_files": sorted(set(output_files)),
    }


def audit_leakage(df: pd.DataFrame, protocol: str, eval_cfg: dict, out_dir: Path):
    df = df.copy()
    df["patient_id"] = df["case_id"].apply(patient_id)
    
    audit_rows = []
    has_leakage = False
    
    if protocol in ("predefined_cv5", "direct_binary_ge2"):
        if "fold_all" not in df.columns:
            return
        folds = sorted(int(v) for v in df["fold_all"].dropna().unique())
        for fold in folds:
            train_pids = set(df[df["fold_all"] != fold]["patient_id"].unique())
            test_pids = set(df[df["fold_all"] == fold]["patient_id"].unique())
            overlap = train_pids.intersection(test_pids)
            if overlap:
                has_leakage = True
            audit_rows.append({
                "protocol": protocol,
                "fold_or_split": f"fold_{fold}",
                "train_patients_count": len(train_pids),
                "test_patients_count": len(test_pids),
                "overlapping_patients_count": len(overlap),
                "overlapping_patients": ",".join(sorted(overlap))
            })
    elif protocol == "holdout_trainval_test":
        holdout = eval_cfg.get("holdout", {}) or {}
        train_splits = {str(v).lower() for v in holdout.get("train_splits", ["train", "val"])}
        test_splits = {str(v).lower() for v in holdout.get("test_splits", ["test"])}
        
        train_pids = set(df[df["split"].astype(str).str.lower().isin(train_splits)]["patient_id"].unique())
        test_pids = set(df[df["split"].astype(str).str.lower().isin(test_splits)]["patient_id"].unique())
        overlap = train_pids.intersection(test_pids)
        if overlap:
            has_leakage = True
        audit_rows.append({
            "protocol": protocol,
            "fold_or_split": "holdout",
            "train_patients_count": len(train_pids),
            "test_patients_count": len(test_pids),
            "overlapping_patients_count": len(overlap),
            "overlapping_patients": ",".join(sorted(overlap))
        })
        
    audit_df = pd.DataFrame(audit_rows)
    audit_path = out_dir / "leakage_audit.csv"
    audit_df.to_csv(audit_path, index=False)
    
    if has_leakage:
        raise ValueError(f"CRITICAL: Train/test patient overlap detected in protocol '{protocol}'! Check {audit_path} for details.")


def compute_metrics_by_fold(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["protocol", "model_name", "feature_family", "classifier_name", "pseudo_set", "fold"]
    if "dataset_variant" in predictions.columns:
        group_cols.insert(0, "dataset_variant")
        
    for keys, group in predictions.groupby(group_cols, dropna=False):
        if len(group) == 0:
            continue
        y_true = group["true_grade"].astype(int).to_numpy()
        y_pred = group["pred_grade"].astype(int).to_numpy()
        
        protocol_val = dict(zip(group_cols, keys)).get("protocol")
        score_cols = [f"prob_grade_{i}" for i in range(4)]
        scores = group[score_cols].to_numpy(dtype=float) if all(col in group.columns for col in score_cols) else None
        
        metrics = compute_metrics_for_protocol(y_true, y_pred, scores, protocol_val)
        row = dict(zip(group_cols, keys))
        row.update(metrics)
        rows.append(row)
        
    return pd.DataFrame(rows)


def compute_confusion_matrices(predictions: pd.DataFrame) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix
    rows = []
    group_cols = ["protocol", "model_name", "feature_family", "classifier_name", "pseudo_set"]
    if "dataset_variant" in predictions.columns:
        group_cols.insert(0, "dataset_variant")
        
    for keys, group in predictions.groupby(group_cols, dropna=False):
        y_true = group["true_grade"].astype(int).to_numpy()
        y_pred = group["pred_grade"].astype(int).to_numpy()
        protocol_val = dict(zip(group_cols, keys)).get("protocol")
        
        labels = [0, 1] if protocol_val == "direct_binary_ge2" else [0, 1, 2, 3]
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        for i, true_label in enumerate(labels):
            for j, pred_label in enumerate(labels):
                row = dict(zip(group_cols, keys))
                row.update({
                    "true_label": true_label,
                    "pred_label": pred_label,
                    "count": int(cm[i, j])
                })
                rows.append(row)
    return pd.DataFrame(rows)


def compute_misclassified_cases(predictions: pd.DataFrame) -> pd.DataFrame:
    misclassified = predictions[predictions["true_grade"] != predictions["pred_grade"]].copy()
    cols = ["dataset_variant", "protocol", "model_name", "feature_family", "classifier_name", "case_id", "patient_id", "vertebra_level", "region", "fold", "true_original_grade", "true_grade", "pred_grade"]
    cols = [col for col in cols if col in misclassified.columns]
    return misclassified[cols]


def compute_missed_g2plus_cases(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx, row in predictions.iterrows():
        is_binary = row.get("protocol") == "direct_binary_ge2"
        true_val = int(row["true_grade"])
        pred_val = int(row["pred_grade"])
        
        is_true_g2plus = (true_val >= 2) if not is_binary else (true_val == 1)
        is_pred_negative = (pred_val < 2) if not is_binary else (pred_val == 0)
        
        if is_true_g2plus and is_pred_negative:
            rows.append(row)
            
    if not rows:
        return pd.DataFrame()
        
    missed_df = pd.DataFrame(rows)
    cols = ["dataset_variant", "protocol", "model_name", "feature_family", "classifier_name", "case_id", "patient_id", "vertebra_level", "region", "fold", "true_original_grade", "true_grade", "pred_grade"]
    cols = [col for col in cols if col in missed_df.columns]
    return missed_df[cols]


def compute_case_processing_errors(cfg: dict) -> pd.DataFrame:
    status_path = Path(cfg["output_root"]) / "03_features" / "measurement_status.csv"
    if not status_path.exists():
        return pd.DataFrame(columns=["case_id", "pseudo_set", "status", "reason"])
    status_df = pd.read_csv(status_path)
    errors = status_df[status_df["status"] != "ok"].copy()
    cols = ["case_id", "pseudo_set", "status", "reason"]
    cols = [col for col in cols if col in errors.columns]
    return errors[cols]


def compute_per_class_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = ["protocol", "model_name", "feature_family", "classifier_name", "pseudo_set"]
    if "dataset_variant" in predictions.columns:
        group_cols.insert(0, "dataset_variant")
        
    for keys, group in predictions.groupby(group_cols, dropna=False):
        y_true = group["true_grade"].astype(int).to_numpy()
        y_pred = group["pred_grade"].astype(int).to_numpy()
        protocol_val = dict(zip(group_cols, keys)).get("protocol")
        
        labels = [0, 1] if protocol_val == "direct_binary_ge2" else [0, 1, 2, 3]
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
        
        base = dict(zip(group_cols, keys))
        for idx, label in enumerate(labels):
            rows.append({
                **base,
                "class_label": label,
                "precision": float(precision[idx]),
                "recall": float(recall[idx]),
                "f1": float(f1[idx]),
                "support": int(support[idx])
            })
    return pd.DataFrame(rows)


SHORTLISTED_METHODS = [
    {
        "method_id": "real_height_linear_svm",
        "display_name": "Real-Height Morphometry",
        "feature_family": "real_height",
        "classifier_name": "linear_svm_balanced"
    },
    {
        "method_id": "healthivert_linear_svm",
        "display_name": "HealthiVert-style Three-Region RHLV",
        "feature_family": "original_healthivert_rhlv_svm",
        "classifier_name": "linear_svm_balanced"
    },
    {
        "method_id": "real_height_plus_healthivert_linear_svm",
        "display_name": "Real-Height + Three-Region RHLV",
        "feature_family": "real_height_plus_original_healthivert",
        "classifier_name": "linear_svm_balanced"
    },
    {
        "method_id": "core_plateau_linear_svm",
        "display_name": "Core-Plateau RHLV",
        "feature_family": "optimized_rhlv_svm",
        "classifier_name": "linear_svm_balanced"
    },
    {
        "method_id": "ap_lr_linear_svm",
        "display_name": "AP-LR RHLV",
        "feature_family": "robust_lr_rhlv_svm",
        "classifier_name": "linear_svm_balanced"
    },
    {
        "method_id": "legacy_aux_linear_svm",
        "display_name": "Aligned Three-Region RHLV + QC",
        "feature_family": "legacy_aux_rhlv_svm",
        "classifier_name": "linear_svm_balanced"
    }
]


def format_metric(row, name):
    val = row.get(name)
    low = row.get(f"{name}_ci95_low")
    high = row.get(f"{name}_ci95_high")
    if pd.isna(val):
        return "-"
    if pd.isna(low) or pd.isna(high):
        return f"{val:.3f}"
    return f"{val:.3f} ({low:.3f}-{high:.3f})"


def build_and_save_paper_table(pooled_metrics: pd.DataFrame, out_dir: Path):
    rows = []
    
    m_cv5 = pooled_metrics[pooled_metrics["protocol"] == "predefined_cv5"]
    m_bin = pooled_metrics[pooled_metrics["protocol"] == "direct_binary_ge2"]
    
    for method in SHORTLISTED_METHODS:
        ff = method["feature_family"]
        clf = method["classifier_name"]
        
        row_cv5 = m_cv5[(m_cv5["feature_family"] == ff) & (m_cv5["classifier_name"] == clf)]
        row_bin = m_bin[(m_bin["feature_family"] == ff) & (m_bin["classifier_name"] == clf)]
        
        result_row = {
            "Method ID": method["method_id"],
            "Display Name": method["display_name"],
            "Classifier": method["classifier_name"],
            "Features": method["feature_family"]
        }
        
        if not row_cv5.empty:
            r = row_cv5.iloc[0]
            result_row["4-class QWK"] = format_metric(r, "qwk")
            result_row["4-class Macro-F1"] = format_metric(r, "macro_f1")
            result_row["4-class MAE"] = format_metric(r, "mae")
            result_row["4-class Accuracy"] = format_metric(r, "accuracy")
        else:
            for k in ["4-class QWK", "4-class Macro-F1", "4-class MAE", "4-class Accuracy"]:
                result_row[k] = "-"
                
        if not row_bin.empty:
            r = row_bin.iloc[0]
            result_row["G2+ Sensitivity"] = format_metric(r, "sensitivity")
            result_row["G2+ Specificity"] = format_metric(r, "specificity")
            result_row["G2+ PPV"] = format_metric(r, "ppv")
            result_row["G2+ NPV"] = format_metric(r, "npv")
            result_row["G2+ F1"] = format_metric(r, "f1")
            result_row["G2+ AUROC"] = format_metric(r, "auroc")
            result_row["G2+ AUPRC"] = format_metric(r, "auprc")
        else:
            for k in ["G2+ Sensitivity", "G2+ Specificity", "G2+ PPV", "G2+ NPV", "G2+ F1", "G2+ AUROC", "G2+ AUPRC"]:
                result_row[k] = "-"
                
        rows.append(result_row)
        
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "paper_table_main.csv", index=False)
    df.to_excel(out_dir / "paper_table_main.xlsx", index=False)


def get_sagittal_slices(case_id: str, target_id: int, out_dir: Path):
    import scipy.ndimage as ndimage
    import nibabel as nib
    
    manifest_path = out_dir.parent / "00_audit" / "case_manifest.csv"
    if not manifest_path.exists():
        return None, None, None, None
        
    try:
        manifest = pd.read_csv(manifest_path)
        sub = manifest[(manifest["case_id"] == case_id) & (manifest["pseudo_mask_exists"] == True)]
        if sub.empty:
            sub = manifest[manifest["case_id"] == case_id]
        if sub.empty:
            return None, None, None, None
            
        row = sub.iloc[0]
        real_p = row.get("real_mask_path")
        fake_p = row.get("pseudo_mask_path")
        if pd.isna(real_p) or pd.isna(fake_p) or not isinstance(real_p, str) or not isinstance(fake_p, str):
            return None, None, None, None
        if not real_p or not fake_p or not Path(real_p).exists() or not Path(fake_p).exists():
            return None, None, None, None
            
        real_img = nib.load(str(real_p))
        real_data = real_img.get_fdata()
        real_mask = (real_data == target_id)
        
        fake_img = nib.load(str(fake_p))
        fake_data = fake_img.get_fdata()
        fake_mask = (fake_data == 255) | (fake_data == target_id)
        
        labeled_3d, count_3d = ndimage.label(fake_mask > 0)
        if count_3d > 1:
            comp_sizes = np.bincount(labeled_3d.ravel())
            largest_idx = comp_sizes[1:].argmax() + 1
            fake_mask_stable = (labeled_3d == largest_idx)
        else:
            fake_mask_stable = fake_mask.copy()
            
        z_indices = np.where(fake_mask_stable)[2]
        if z_indices.size == 0:
            return None, None, None, None
        lr_center = int(np.mean(z_indices))
        
        real_slice = real_mask[:, :, lr_center]
        fake_slice = fake_mask_stable[:, :, lr_center]
        
        H_real = np.sum(real_mask, axis=0)
        H_fake = np.sum(fake_mask_stable, axis=0)
        H_loss = np.zeros_like(H_fake, dtype=float)
        mask = (H_fake > 0)
        H_loss[mask] = (H_fake[mask] - H_real[mask]) / (H_fake[mask] + 1e-6)
        H_loss = np.clip(H_loss, 0, 1)
        
        return real_slice, fake_slice, H_loss, lr_center
    except Exception as e:
        print(f"Error loading sagittal slices for case {case_id}: {e}")
        return None, None, None, None


def generate_publication_figure_local(matrix_df, predictions_by_config, out_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(18, 16))
    
    ax_a = fig.add_subplot(2, 2, 1)
    ax_a.set_title("A. Method Schematic & Pipeline Flow", fontsize=14, fontweight='bold', pad=15)
    ax_a.axis("off")
    
    box_props_input = dict(boxstyle="round,pad=0.6", fc="#e6f2ff", ec="#0066cc", lw=1.5)
    box_props_feature = dict(boxstyle="round,pad=0.6", fc="#e6ffe6", ec="#009933", lw=1.5)
    box_props_clf = dict(boxstyle="round,pad=0.6", fc="#fff2e6", ec="#ff6600", lw=1.5)
    box_props_output = dict(boxstyle="round,pad=0.6", fc="#ffe6ff", ec="#cc00cc", lw=1.5)
    
    ax_a.text(0.15, 0.8, "Real Vertebra Mask\n(observed fracture)", ha="center", va="center", bbox=box_props_input, fontsize=10)
    ax_a.text(0.15, 0.6, "Pseudo-Healthy Mask\n(counterfactual GAN)", ha="center", va="center", bbox=box_props_input, fontsize=10)
    
    ax_a.text(0.5, 0.7, "RHLV Feature Extraction\n- Sagittal Height Loss\n- Left-Right Asymmetry\n- Quality Control (QC)", ha="center", va="center", bbox=box_props_feature, fontsize=10)
    
    ax_a.text(0.85, 0.7, "Dedicated Classifiers\n- Linear SVM\n- Logistic Regression\n- Hist-GBM / Trees", ha="center", va="center", bbox=box_props_clf, fontsize=10)
    
    ax_a.text(0.85, 0.35, "Clinical Screen / Grade\n- 4-class Genant (0-3)\n- Direct Binary G2+", ha="center", va="center", bbox=box_props_output, fontsize=10)
    
    ax_a.annotate("", xy=(0.33, 0.75), xytext=(0.28, 0.8), arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))
    ax_a.annotate("", xy=(0.33, 0.65), xytext=(0.28, 0.6), arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))
    ax_a.annotate("", xy=(0.69, 0.7), xytext=(0.67, 0.7), arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))
    ax_a.annotate("", xy=(0.85, 0.47), xytext=(0.85, 0.58), arrowprops=dict(arrowstyle="->", lw=1.5, color="gray"))

    ax_b = fig.add_subplot(2, 2, 2)
    ax_b.set_title("B. Performance Forest Plot (95% CI)", fontsize=14, fontweight='bold', pad=15)
    
    shortlisted_methods_mapping = {
        "real_height_linear_svm_balanced": "Real-Height Morphometry",
        "original_healthivert_rhlv_svm_linear_svm_balanced": "HealthiVert-style Three-Region RHLV",
        "real_height_plus_original_healthivert_linear_svm_balanced": "Real-Height + Three-Region RHLV",
        "optimized_rhlv_svm_linear_svm_balanced": "Core-Plateau RHLV",
        "robust_lr_rhlv_svm_linear_svm_balanced": "AP-LR RHLV",
        "legacy_aux_rhlv_svm_linear_svm_balanced": "Aligned Three-Region RHLV + QC"
    }
    
    method_ids = list(shortlisted_methods_mapping.keys())
    display_names = list(shortlisted_methods_mapping.values())
    
    def parse_ci(ci_str):
        if not ci_str or ci_str == "N/A" or not isinstance(ci_str, str):
            return 0.0, 0.0
        try:
            parts = ci_str.strip("[]()").split(",")
            return float(parts[0]), float(parts[1])
        except Exception:
            return 0.0, 0.0

    y_pos = np.arange(len(method_ids))
    qwk_pts, qwk_lows, qwk_highs = [], [], []
    sens_pts, sens_lows, sens_highs = [], [], []
    
    for name in method_ids:
        sub_4c = matrix_df[(matrix_df["Method"] == name) & (matrix_df["Task"] == "4-class")]
        if not sub_4c.empty:
            pt = float(sub_4c.iloc[0]["QWK"])
            l, h = parse_ci(sub_4c.iloc[0]["QWK CI"])
            qwk_pts.append(pt)
            qwk_lows.append(pt - l if pt - l > 0 else 0)
            qwk_highs.append(h - pt if h - pt > 0 else 0)
        else:
            qwk_pts.append(0); qwk_lows.append(0); qwk_highs.append(0)
            
        sub_bin = matrix_df[(matrix_df["Method"] == name) & (matrix_df["Task"] == "direct_binary")]
        if not sub_bin.empty:
            pt = float(sub_bin.iloc[0]["G2+ Sens"])
            l, h = parse_ci(sub_bin.iloc[0]["G2+ Sens CI"])
            sens_pts.append(pt)
            sens_lows.append(pt - l if pt - l > 0 else 0)
            sens_highs.append(h - pt if h - pt > 0 else 0)
        else:
            sens_pts.append(0); sens_lows.append(0); sens_highs.append(0)

    ax_b.errorbar(qwk_pts, y_pos - 0.15, xerr=[qwk_lows, qwk_highs], fmt="o", color="#0066cc", label="4-class QWK", capsize=4, elinewidth=1.5)
    ax_b.errorbar(sens_pts, y_pos + 0.15, xerr=[sens_lows, sens_highs], fmt="s", color="#ff6600", label="Direct G2+ Sensitivity", capsize=4, elinewidth=1.5)
    
    ax_b.set_xlabel("Metric Value", fontsize=11)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(display_names, fontsize=9)
    ax_b.invert_yaxis()
    ax_b.legend(loc="lower left", frameon=True)
    ax_b.grid(True, linestyle="--", alpha=0.5)

    ax_c = fig.add_subplot(2, 2, 3)
    ax_c.set_title("C. Direct G2+ Screening Pareto Frontier", fontsize=14, fontweight='bold', pad=15)
    
    color_map = {
        "original_healthivert_rhlv_svm": "#4285F4",
        "real_height_plus_original_healthivert": "#8F42F4",
        "original_noscale_rhlv_svm": "#EA4335",
        "legacy_rhlv_svm": "#FBBC05",
        "robust_lr_rhlv_svm": "#34A853",
        "legacy_aux_rhlv_svm": "#8A2BE2"
    }
    
    marker_map = {
        "legacy_linear_svc_balanced": "o",
        "logistic_regression_balanced": "s",
        "hist_gradient_boosting": "^"
    }
    
    for name in method_ids:
        sub_bin = matrix_df[(matrix_df["Method"] == name) & (matrix_df["Task"] == "direct_binary")]
        if sub_bin.empty:
            continue
        row = sub_bin.iloc[0]
        sens = float(row["G2+ Sens"])
        spec = float(row["G2+ Spec"])
        
        color = "#888888"
        for k, col in color_map.items():
            if k in name:
                color = col
                break
                
        marker = "o"
        for k, mark in marker_map.items():
            if k in name:
                marker = mark
                break
                
        ax_c.scatter(spec, sens, color=color, marker=marker, s=150, edgecolors='k', zorder=5)
        lbl = display_names[method_ids.index(name)].split(" (")[-1].replace(")", "")
        ax_c.text(spec + 0.002, sens + 0.002, lbl, fontsize=8, alpha=0.8)
        
    ax_c.set_xlabel("Specificity", fontsize=11)
    ax_c.set_ylabel("Sensitivity (Recall)", fontsize=11)
    ax_c.grid(True, linestyle="--", alpha=0.5)
    
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Linear SVM', markerfacecolor='gray', markersize=10, markeredgecolor='k'),
        Line2D([0], [0], marker='s', color='w', label='Logistic Regression', markerfacecolor='gray', markersize=10, markeredgecolor='k'),
        Line2D([0], [0], marker='^', color='w', label='Hist-GBM', markerfacecolor='gray', markersize=10, markeredgecolor='k'),
        Line2D([0], [0], marker='s', color='w', label='Original Scaled', markerfacecolor='#4285F4', markersize=10),
        Line2D([0], [0], marker='s', color='w', label='Original No-Scale', markerfacecolor='#EA4335', markersize=10),
        Line2D([0], [0], marker='s', color='w', label='Legacy Scale-Free', markerfacecolor='#FBBC05', markersize=10),
        Line2D([0], [0], marker='s', color='w', label='Robust sagittal + LR', markerfacecolor='#34A853', markersize=10),
        Line2D([0], [0], marker='s', color='w', label='Legacy + Auxiliary', markerfacecolor='#8A2BE2', markersize=10),
    ]
    ax_c.legend(handles=legend_elements, loc="lower left", frameon=True, fontsize=9)
    
    ax_d = fig.add_subplot(2, 2, 4)
    ax_d.axis("off")
    
    sub_4class = matrix_df[matrix_df["Task"] == "4-class"]
    best_4class_method = "legacy_aux_rhlv_svm_linear_svm_balanced"
    if not sub_4class.empty:
        best_4class_method = sub_4class.sort_values(by="QWK", ascending=False).iloc[0]["Method"]
    
    sub_binary = matrix_df[matrix_df["Task"] == "direct_binary"]
    best_binary_method = "legacy_aux_rhlv_svm_linear_svm_balanced"
    if not sub_binary.empty:
        best_binary_method = sub_binary.sort_values(by="G2+ Sens", ascending=False).iloc[0]["Method"]
        
    pos = ax_d.get_position()
    ax_cm1 = fig.add_axes([pos.x0, pos.y0 + 0.05, pos.width * 0.45, pos.height * 0.85])
    ax_cm2 = fig.add_axes([pos.x0 + pos.width * 0.55, pos.y0 + 0.05, pos.width * 0.45, pos.height * 0.85])
    
    key_4c = (best_4class_method, "4-class")
    if key_4c in predictions_by_config:
        pred_data_4c = predictions_by_config[key_4c]
        cm_4c = confusion_matrix(pred_data_4c["trues"], pred_data_4c["preds"], labels=[0, 1, 2, 3])
        cm_4c_norm = cm_4c.astype('float') / (cm_4c.sum(axis=1)[:, np.newaxis] + 1e-8)
        
        sns.heatmap(cm_4c_norm, annot=True, fmt=".2f", cmap="Blues", cbar=False, ax=ax_cm1, xticklabels=[0,1,2,3], yticklabels=[0,1,2,3])
        disp_4c = shortlisted_methods_mapping.get(best_4class_method, best_4class_method)
        ax_cm1.set_title(f"Best 4-Class:\n{disp_4c}", fontsize=8, fontweight='bold')
        ax_cm1.set_xlabel("Predicted Grade", fontsize=8)
        ax_cm1.set_ylabel("True Grade", fontsize=8)
        
        for i in range(4):
            for j in range(4):
                ax_cm1.text(j + 0.5, i + 0.75, f"({cm_4c[i, j]})", ha="center", va="center", color="black" if cm_4c_norm[i, j] < 0.5 else "white", fontsize=8)
    else:
        ax_cm1.text(0.5, 0.5, "Data missing", ha="center", va="center")
        ax_cm1.axis("off")

    key_bin = (best_binary_method, "direct_binary")
    if key_bin in predictions_by_config:
        pred_data_bin = predictions_by_config[key_bin]
        cm_bin = confusion_matrix(pred_data_bin["trues"], pred_data_bin["preds"], labels=[0, 1])
        cm_bin_norm = cm_bin.astype('float') / (cm_bin.sum(axis=1)[:, np.newaxis] + 1e-8)
        
        sns.heatmap(cm_bin_norm, annot=True, fmt=".2f", cmap="Oranges", cbar=False, ax=ax_cm2, xticklabels=["G0/1", "G2/3"], yticklabels=["G0/1", "G2/3"])
        disp_bin = shortlisted_methods_mapping.get(best_binary_method, best_binary_method)
        ax_cm2.set_title(f"Best Binary G2+:\n{disp_bin}", fontsize=8, fontweight='bold')
        ax_cm2.set_xlabel("Predicted", fontsize=8)
        ax_cm2.set_ylabel("True", fontsize=8)
        
        for i in range(2):
            for j in range(2):
                ax_cm2.text(j + 0.5, i + 0.75, f"({cm_bin[i, j]})", ha="center", va="center", color="black" if cm_bin_norm[i, j] < 0.5 else "white", fontsize=8)
    else:
        ax_cm2.text(0.5, 0.5, "Data missing", ha="center", va="center")
        ax_cm2.axis("off")
            
    fig.text(pos.x0 + pos.width * 0.5, pos.y0 + pos.height * 0.95, "D. Confusion Matrices (Row Normalized)", ha="center", fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(out_dir / "paper_figure_main.png", dpi=150, bbox_inches='tight')
    plt.close()


def generate_qualitative_figure_local(meas_df, pred_4c_path, out_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    
    df_preds_4c = pd.read_csv(pred_4c_path)
    df_preds_method = df_preds_4c[
        (df_preds_4c["feature_family"] == "legacy_aux_rhlv_svm") & 
        (df_preds_4c["classifier_name"] == "linear_svm_balanced")
    ]
    if df_preds_method.empty:
        df_preds_method = df_preds_4c
        
    correct_g2 = df_preds_method[(df_preds_method["true_grade"] >= 2) & (df_preds_method["pred_grade"] >= 2)]
    case_correct = correct_g2.iloc[0]["case_id"] if not correct_g2.empty else df_preds_method.iloc[0]["case_id"]
    
    missed_g2 = df_preds_method[(df_preds_method["true_grade"] >= 2) & (df_preds_method["pred_grade"] < 2)]
    case_missed = missed_g2.iloc[0]["case_id"] if not missed_g2.empty else df_preds_method.iloc[0]["case_id"]
    
    qc_candidates = meas_df[(meas_df["fake_component_count"] > 1) | (meas_df["lr_asymmetry_index"] > 0.12)]
    case_qc = qc_candidates.iloc[0]["case_id"] if not qc_candidates.empty else (meas_df.sort_values(by="lr_asymmetry_index", ascending=False).iloc[0]["case_id"] if not meas_df.empty else case_correct)
    
    cases = [
        ("Correct G2+", case_correct),
        ("Missed G2+", case_missed),
        ("QC / Asymmetry Failure", case_qc)
    ]
    
    fig, axes = plt.subplots(3, 5, figsize=(15, 10))
    
    for row_idx, (label, case_id) in enumerate(cases):
        row_data_clean_sub = meas_df[meas_df["case_id"] == case_id]
        if row_data_clean_sub.empty:
            for col_idx in range(5):
                axes[row_idx, col_idx].text(0.5, 0.5, "Data missing", ha="center", va="center")
                axes[row_idx, col_idx].axis("off")
            continue
            
        row_data_clean = row_data_clean_sub.iloc[0]
        target_id = int(case_id.rsplit("_", 1)[1])
        
        real_slice, fake_slice, H_loss, lr_center = get_sagittal_slices(case_id, target_id, out_dir)
        
        if real_slice is None:
            for col_idx in range(5):
                axes[row_idx, col_idx].text(0.5, 0.5, "Image NIfTI files missing", ha="center", va="center")
                axes[row_idx, col_idx].axis("off")
            axes[row_idx, 0].text(-15, 30, label, ha="right", va="center", rotation=90, fontsize=11, fontweight='bold')
            continue
            
        pred_sub = df_preds_method[df_preds_method["case_id"] == case_id]
        true_grade = int(pred_sub.iloc[0]["true_grade"]) if not pred_sub.empty else -1
        pred_grade = int(pred_sub.iloc[0]["pred_grade"]) if not pred_sub.empty else -1
        prob_g2 = 0.0
        if not pred_sub.empty:
            prob_g2 = float(pred_sub.iloc[0].get("prob_grade_2", 0) + pred_sub.iloc[0].get("prob_grade_3", 0))
        
        axes[row_idx, 0].imshow(np.rot90(real_slice), cmap="bone")
        axes[row_idx, 0].set_title(f"Real Mask (LR={lr_center})", fontsize=10)
        axes[row_idx, 0].axis("off")
        
        axes[row_idx, 1].imshow(np.rot90(fake_slice), cmap="bone")
        axes[row_idx, 1].set_title("Pseudo-Healthy Mask", fontsize=10)
        axes[row_idx, 1].axis("off")
        
        overlay = np.zeros((real_slice.shape[0], real_slice.shape[1], 3))
        overlay[fake_slice > 0, 1] = 0.8  # Green for fake
        overlay[real_slice > 0, 0] = 0.8  # Red for real
        overlay[(real_slice > 0) & (fake_slice > 0), 0:2] = 0.8  # Yellow
        axes[row_idx, 2].imshow(np.rot90(overlay))
        axes[row_idx, 2].set_title("Overlay (Red=Real, Grn=Fake)", fontsize=10)
        axes[row_idx, 2].axis("off")
        
        im = axes[row_idx, 3].imshow(H_loss, cmap="hot", vmin=0.0, vmax=1.0)
        axes[row_idx, 3].set_title("Height-Loss Heatmap", fontsize=10)
        axes[row_idx, 3].axis("off")
        fig.colorbar(im, ax=axes[row_idx, 3], shrink=0.7)
        
        ax_txt = axes[row_idx, 4]
        ax_txt.axis("off")
        
        qc_failed = (row_data_clean.get("fake_component_count", 1) > 1) or (row_data_clean.get("negative_loss_fraction", 0.0) > 0.1)
        qc_flag = "FAIL" if qc_failed else "PASS"
        
        txt = (
            f"Case ID: {case_id}\n"
            f"True Genant Grade: G{true_grade}\n"
            f"Predicted Grade: G{pred_grade}\n"
            f"G2+ Probability: {prob_g2:.4f}\n"
            f"Sagittal RHLV Max: {row_data_clean.get('rhlv_sag_max', 0.0):.4f}\n"
            f"LR Asymmetry Index: {row_data_clean.get('lr_asymmetry_index', 0.0):.4f}\n"
            f"QC Flag: {qc_flag}"
        )
        
        ax_txt.text(0.05, 0.5, txt, ha="left", va="center", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.5", fc="#f9f9f9", ec="gray", lw=1))
        
        axes[row_idx, 0].text(-15, real_slice.shape[0]//2, label, ha="right", va="center", rotation=90, fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(out_dir / "qualitative_cases.png", dpi=150, bbox_inches='tight')
    plt.close()


def compile_final_paper_outputs(cfg: dict, out_dir: Path):
    import shutil
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    meas_path = out_dir.parent / "03_features" / "measurements.csv"
    if meas_path.exists():
        shutil.copy(meas_path, out_dir / "features.csv")
        
    pred_4c_path = out_dir / "predictions_predefined_cv5.csv"
    if not pred_4c_path.exists():
        pred_4c_path = out_dir / "predictions_holdout_trainval_test.csv"
    pred_bin_path = out_dir / "predictions_direct_binary_ge2.csv"
    
    if pred_4c_path.exists():
        shutil.copy(pred_4c_path, out_dir / "predictions_oof.csv")
    if pred_bin_path.exists():
        shutil.copy(pred_bin_path, out_dir / "predictions_oof_binary_g2plus.csv")
        
    dfs_pred = []
    if pred_4c_path.exists():
        dfs_pred.append(pd.read_csv(pred_4c_path))
    if pred_bin_path.exists():
        dfs_pred.append(pd.read_csv(pred_bin_path))
        
    if not dfs_pred:
        print("No predictions found to compile final paper outputs.")
        return
        
    all_preds = pd.concat(dfs_pred, ignore_index=True)
    
    fold_metrics = compute_metrics_by_fold(all_preds)
    fold_metrics.to_csv(out_dir / "metrics_by_fold.csv", index=False)
    
    metrics_4c_path = out_dir / "metrics_predefined_cv5.csv"
    if not metrics_4c_path.exists():
        metrics_4c_path = out_dir / "metrics_holdout_trainval_test.csv"
    metrics_bin_path = out_dir / "metrics_direct_binary_ge2.csv"
    dfs_metrics = []
    if metrics_4c_path.exists():
        dfs_metrics.append(pd.read_csv(metrics_4c_path))
    if metrics_bin_path.exists():
        dfs_metrics.append(pd.read_csv(metrics_bin_path))
        
    if dfs_metrics:
        pooled_metrics = pd.concat(dfs_metrics, ignore_index=True)
        pooled_metrics.to_csv(out_dir / "metrics_pooled.csv", index=False)
        pooled_metrics.to_csv(out_dir / "metrics_summary_bootstrap.csv", index=False)
    
    paired_4c_path = out_dir / f"paired_comparisons_predefined_cv5.csv"
    if not paired_4c_path.exists():
        paired_4c_path = out_dir / f"paired_comparisons_holdout_trainval_test.csv"
    paired_bin_path = out_dir / f"paired_comparisons_direct_binary_ge2.csv"
    dfs_paired = []
    if paired_4c_path.exists():
        dfs_paired.append(pd.read_csv(paired_4c_path))
    if paired_bin_path.exists():
        dfs_paired.append(pd.read_csv(paired_bin_path))
    if dfs_paired:
        paired_diffs = pd.concat(dfs_paired, ignore_index=True)
        paired_diffs.to_csv(out_dir / "paired_bootstrap_differences.csv", index=False)
        
    per_class = compute_per_class_metrics(all_preds)
    per_class.to_csv(out_dir / "per_class_metrics.csv", index=False)
    
    cms = compute_confusion_matrices(all_preds)
    cms.to_csv(out_dir / "confusion_matrices.csv", index=False)
    
    case_processing_errors = compute_case_processing_errors(cfg)
    case_processing_errors.to_csv(out_dir / "case_processing_errors.csv", index=False)
    
    misclassified = compute_misclassified_cases(all_preds)
    misclassified.to_csv(out_dir / "misclassified_cases.csv", index=False)
    
    missed = compute_missed_g2plus_cases(all_preds)
    missed.to_csv(out_dir / "missed_g2plus_cases.csv", index=False)
    
    if dfs_metrics:
        build_and_save_paper_table(pooled_metrics, out_dir)
        
    try:
        if dfs_metrics:
            matrix_rows = []
            for _, r in pooled_metrics.iterrows():
                method_id = f"{r['feature_family']}_{r['classifier_name']}"
                task = "4-class" if r["protocol"] in ("predefined_cv5", "holdout_trainval_test") else "direct_binary"
                qwk_ci = f"[{r.get('qwk_ci95_low', 0):.4f},{r.get('qwk_ci95_high', 0):.4f}]" if "qwk_ci95_low" in r else "N/A"
                sens_ci = f"[{r.get('sensitivity_ci95_low', 0):.4f},{r.get('sensitivity_ci95_high', 0):.4f}]" if "sensitivity_ci95_low" in r else "N/A"
                matrix_rows.append({
                    "Method": method_id,
                    "Task": task,
                    "QWK": r.get("qwk", 0.0),
                    "QWK CI": qwk_ci,
                    "G2+ Sens": r.get("sensitivity", 0.0),
                    "G2+ Sens CI": sens_ci,
                    "G2+ Spec": r.get("specificity", 0.0)
                })
            matrix_df = pd.DataFrame(matrix_rows)
            
            predictions_by_config = {}
            for keys, gp in all_preds.groupby(["feature_family", "classifier_name", "protocol"]):
                ff, clf, prot = keys
                method_id = f"{ff}_{clf}"
                task = "4-class" if prot in ("predefined_cv5", "holdout_trainval_test") else "direct_binary"
                predictions_by_config[(method_id, task)] = {
                    "trues": gp["true_grade"].astype(int).to_numpy(),
                    "preds": gp["pred_grade"].astype(int).to_numpy()
                }
                
            fig_out_dir = out_dir.parent / "05_figures"
            fig_out_dir.mkdir(parents=True, exist_ok=True)
            generate_publication_figure_local(matrix_df, predictions_by_config, fig_out_dir)
    except Exception as e:
        print(f"Warning: Failed to generate publication main figure: {e}")
        import traceback
        traceback.print_exc()
        
    try:
        fig_out_dir = out_dir.parent / "05_figures"
        meas_df = pd.read_csv(meas_path) if meas_path.exists() else pd.DataFrame()
        if not meas_df.empty and pred_4c_path.exists():
            if "fold" not in meas_df.columns and "fold_all" in meas_df.columns:
                meas_df["fold"] = meas_df["fold_all"]
            generate_qualitative_figure_local(meas_df, pred_4c_path, fig_out_dir)
    except Exception as e:
        print(f"Warning: Failed to generate qualitative cases figure: {e}")
        import traceback
        traceback.print_exc()
