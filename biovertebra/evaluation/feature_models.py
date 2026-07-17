from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from biovertebra.metrics.bootstrap import bootstrap_metric_ci
from biovertebra.metrics.grading import canonical_metrics, normalize_probabilities
from biovertebra.figures import plot_confusion_matrix
from .adapters import load_external_prediction_table
from .protocols import attach_protocol_columns
from .schema import canonicalize_prediction_table


def _feature_columns(df: pd.DataFrame, requested: Iterable[str]) -> list[str]:
    return [col for col in requested if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]


def _model() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
        ]
    )


def _predict_model(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    y_train = train["true_grade"].astype(int).to_numpy()
    if len(np.unique(y_train)) < 2:
        pred = np.full(len(test), int(y_train[0]) if len(y_train) else 0)
        probs = np.zeros((len(test), 4), dtype=float)
        probs[:, int(pred[0])] = 1.0
        return pred, probs
    estimator = _model()
    estimator.fit(train[columns], y_train)
    pred = estimator.predict(test[columns]).astype(int)
    probs = normalize_probabilities(estimator.predict_proba(test[columns]), n_classes=4)
    classes = estimator.named_steps["svm"].classes_.astype(int)
    if probs is not None and len(classes) != 4:
        full = np.zeros((len(test), 4), dtype=float)
        for idx, cls in enumerate(classes):
            if 0 <= cls <= 3:
                full[:, cls] = estimator.predict_proba(test[columns])[:, idx]
        probs = normalize_probabilities(full, n_classes=4)
    return pred, probs


def _prediction_rows(test: pd.DataFrame, pred: np.ndarray, probs: np.ndarray | None, *, feature_family: str, model_name: str, protocol: str) -> pd.DataFrame:
    out = test[["case_id", "patient_id", "vertebra_level", "region", "split", "fold", "true_grade"]].copy()
    out["pred_grade"] = pred.astype(int)
    probs = normalize_probabilities(probs, n_classes=4)
    for cls in range(4):
        out[f"prob_grade_{cls}"] = probs[:, cls] if probs is not None else np.nan
    out["feature_family"] = feature_family
    out["model_name"] = model_name
    out["protocol"] = protocol
    out["label_policy"] = "configured"
    return canonicalize_prediction_table(out)


def _evaluate_predictions(predictions: pd.DataFrame, bootstrap_samples: int, seed: int) -> pd.DataFrame:
    rows = []
    group_cols = ["protocol", "model_name", "feature_family", "split"]
    for keys, group in predictions.groupby(group_cols, dropna=False):
        y_true = group["true_grade"].astype(int).to_numpy()
        y_pred = group["pred_grade"].astype(int).to_numpy()
        score_cols = [f"prob_grade_{idx}" for idx in range(4)]
        scores = group[score_cols].to_numpy(dtype=float) if all(col in group for col in score_cols) else None
        metrics = canonical_metrics(y_true, y_pred, scores)
        row = dict(zip(group_cols, keys))
        row.update(metrics)
        if bootstrap_samples > 0 and len(group) >= 8:
            for metric_name in ("qwk", "macro_f1", "balanced_accuracy", "mae", "within_1_accuracy"):
                try:
                    ci = bootstrap_metric_ci(y_true, y_pred, scores, n_bootstrap=bootstrap_samples, seed=seed).get(metric_name, {})
                    row[f"{metric_name}_ci_low"] = ci.get("ci95_low", np.nan)
                    row[f"{metric_name}_ci_high"] = ci.get("ci95_high", np.nan)
                except Exception:
                    row[f"{metric_name}_ci_low"] = np.nan
                    row[f"{metric_name}_ci_high"] = np.nan
        rows.append(row)

    if "cv5" in set(predictions["protocol"]):
        group_cols_cv = ["protocol", "model_name", "feature_family"]
        for keys, group in predictions.groupby(group_cols_cv, dropna=False):
            if str(keys[0]) != "cv5":
                continue
            metrics = canonical_metrics(
                group["true_grade"].astype(int).to_numpy(),
                group["pred_grade"].astype(int).to_numpy(),
                group[[f"prob_grade_{idx}" for idx in range(4)]].to_numpy(dtype=float),
            )
            row = dict(zip(group_cols_cv, keys))
            row["split"] = "cv_all"
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows)


def _rule_predictions(df: pd.DataFrame, feature: str, *, family: str, protocol: str) -> pd.DataFrame:
    if feature not in df.columns:
        return pd.DataFrame()
    values = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
    pred = np.full(len(df), 0, dtype=int)
    pred[values >= 0.20] = 1
    pred[values >= 0.25] = 2
    pred[values >= 0.40] = 3
    pred[~np.isfinite(values)] = 0
    probs = np.zeros((len(df), 4), dtype=float)
    probs[np.arange(len(df)), pred] = 1.0
    return _prediction_rows(df, pred, probs, feature_family=family, model_name=f"{family}_genant_rule", protocol=protocol)


def _run_holdout(df: pd.DataFrame, feature_groups: dict, eval_splits: list[str], protocol: str) -> list[pd.DataFrame]:
    predictions = []
    train = df[df["split"].astype(str).str.lower().eq("train")].copy()
    test_all = df[df["split"].astype(str).str.lower().isin([split.lower() for split in eval_splits])].copy()
    if train.empty or test_all.empty:
        return predictions
    for family, columns_requested in feature_groups.items():
        columns = _feature_columns(df, columns_requested)
        if not columns:
            continue
        pred, probs = _predict_model(train, test_all, columns)
        predictions.append(_prediction_rows(test_all, pred, probs, feature_family=family, model_name=f"{family}_svm_rbf", protocol=protocol))
    for family, feature in {"central_rhlv": "central_rhlv_max", "focal_rhlv": "focal_rhlv_max", "endplate_rhlv": "endplate_rhlv_max"}.items():
        rule = _rule_predictions(test_all, feature, family=family, protocol=protocol)
        if not rule.empty:
            predictions.append(rule)
    return predictions


def _run_cv(df: pd.DataFrame, feature_groups: dict, protocol: str) -> list[pd.DataFrame]:
    predictions = []
    folds = sorted(int(fold) for fold in pd.Series(df["fold"]).dropna().unique() if int(fold) >= 0)
    for family, columns_requested in feature_groups.items():
        columns = _feature_columns(df, columns_requested)
        if not columns:
            continue
        fold_predictions = []
        for fold in folds:
            train = df[df["fold"] != fold]
            test = df[df["fold"] == fold]
            if train.empty or test.empty:
                continue
            pred, probs = _predict_model(train, test, columns)
            fold_predictions.append(_prediction_rows(test, pred, probs, feature_family=family, model_name=f"{family}_svm_rbf", protocol=protocol))
        if fold_predictions:
            predictions.append(pd.concat(fold_predictions, ignore_index=True))
    for family, feature in {"central_rhlv": "central_rhlv_max", "focal_rhlv": "focal_rhlv_max", "endplate_rhlv": "endplate_rhlv_max"}.items():
        rule = _rule_predictions(df, feature, family=family, protocol=protocol)
        if not rule.empty:
            predictions.append(rule)
    return predictions


def _load_feature_table(spec: dict) -> pd.DataFrame:
    path = Path(spec["path"])
    if not path.exists():
        return pd.DataFrame()
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def _table_path_status(spec: dict) -> dict[str, object]:
    path = Path(spec.get("path", ""))
    return {
        "name": spec.get("name", path.stem if str(path) else ""),
        "path": str(path),
        "exists": path.exists(),
    }


def _protocol_status(df: pd.DataFrame, eval_splits: list[str]) -> dict[str, object]:
    split_counts = df["split"].astype(str).str.lower().value_counts().sort_index().to_dict() if "split" in df.columns else {}
    eval_split_set = {str(split).lower() for split in eval_splits}
    n_train = int(split_counts.get("train", 0))
    n_eval = int(sum(count for split, count in split_counts.items() if split in eval_split_set))
    return {
        "split_counts": split_counts,
        "n_train": n_train,
        "n_eval": n_eval,
        "eval_splits": sorted(eval_split_set),
    }


def run_feature_evaluation(config: dict, records: pd.DataFrame, out_dir: str | Path, protocol: str) -> dict[str, object]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eval_cfg = config.get("evaluation", {})
    feature_groups = eval_cfg.get("feature_groups", {})
    bootstrap_samples = int(eval_cfg.get("bootstrap_samples", 0) or 0)
    seed = int(config.get("seed", 42))
    n_splits = int(eval_cfg.get("cv_splits", 5))

    all_predictions = []
    diagnostics: list[dict[str, object]] = []
    for spec in eval_cfg.get("feature_tables", []):
        table_status = _table_path_status(spec)
        if not table_status["exists"]:
            diagnostics.append({**table_status, "status": "skipped", "reason": "feature_table_missing"})
            continue
        table = _load_feature_table(spec)
        if table.empty:
            diagnostics.append({**table_status, "status": "skipped", "reason": "feature_table_empty"})
            continue
        initial_rows = int(len(table))
        if "pseudo_set" in table.columns and spec.get("pseudo_set"):
            available_pseudo_sets = sorted(str(value) for value in table["pseudo_set"].dropna().unique())
            table = table[table["pseudo_set"].astype(str) == str(spec["pseudo_set"])].copy()
            if table.empty:
                diagnostics.append(
                    {
                        **table_status,
                        "status": "skipped",
                        "reason": "pseudo_set_filter_empty",
                        "requested_pseudo_set": str(spec["pseudo_set"]),
                        "available_pseudo_sets": available_pseudo_sets,
                        "initial_rows": initial_rows,
                    }
                )
                continue
        if not feature_groups:
            diagnostics.append({**table_status, "status": "skipped", "reason": "no_feature_groups_configured", "n_rows": int(len(table))})
            continue
        table = attach_protocol_columns(table, records, protocol=protocol, n_splits=n_splits, seed=seed)
        protocol_info = _protocol_status(table, eval_cfg.get("eval_splits", ["val", "valid", "test"]))
        if protocol == "holdout" and (protocol_info["n_train"] == 0 or protocol_info["n_eval"] == 0):
            diagnostics.append({**table_status, "status": "skipped", "reason": "holdout_split_unavailable", **protocol_info})
            continue
        missing_families = {}
        for family, requested in feature_groups.items():
            columns = _feature_columns(table, requested)
            if not columns:
                missing_families[family] = {
                    "requested": list(requested),
                    "present": [col for col in requested if col in table.columns],
                }
        if len(missing_families) == len(feature_groups):
            diagnostics.append(
                {
                    **table_status,
                    "status": "skipped",
                    "reason": "no_numeric_feature_columns",
                    "n_rows": int(len(table)),
                    "feature_groups": missing_families,
                }
            )
            continue
        if protocol == "cv5":
            predictions = _run_cv(table, feature_groups, protocol)
        else:
            predictions = _run_holdout(table, feature_groups, eval_cfg.get("eval_splits", ["val", "valid", "test"]), protocol)
        diagnostics.append(
            {
                **table_status,
                "status": "processed" if predictions else "skipped",
                "reason": None if predictions else "no_predictions_generated",
                "n_rows": int(len(table)),
                "protocol": protocol,
                **protocol_info,
                "missing_feature_groups": missing_families,
            }
        )
        for pred in predictions:
            pred["source_table"] = spec.get("name", Path(spec["path"]).stem)
            all_predictions.append(pred)

    for spec in eval_cfg.get("prediction_tables", []):
        path = Path(spec["path"])
        if not path.exists():
            diagnostics.append({"name": spec.get("model_name", path.stem), "path": str(path), "status": "skipped", "reason": "prediction_table_missing"})
            continue
        defaults = {"model_name": spec.get("model_name", path.stem), "feature_family": spec.get("feature_family", "external"), "protocol": protocol}
        table = load_external_prediction_table(path, defaults=defaults)
        if table.empty:
            diagnostics.append({"name": defaults["model_name"], "path": str(path), "status": "skipped", "reason": "prediction_table_empty"})
            continue
        record_cols = ["case_id", "patient_id", "vertebra_level", "region", "split", "true_grade"]
        table = table.merge(records[record_cols], on="case_id", how="left", suffixes=("", "_records"))
        for col in record_cols:
            alt = f"{col}_records"
            if alt in table.columns:
                table[col] = table[col].fillna(table[alt]) if col in table.columns else table[alt]
                table = table.drop(columns=[alt])
        all_predictions.append(canonicalize_prediction_table(table, defaults=defaults))
        diagnostics.append({"name": defaults["model_name"], "path": str(path), "status": "processed", "n_rows": int(len(table))})

    if not all_predictions:
        message = {
            "status": "skipped",
            "reason": "no_predictions_generated",
            "diagnostics": diagnostics,
            "next_steps": [
                "Run `python -m biovertebra.paper.analyze --config <config> --profile <profile>` before feature-table evaluation.",
                "Check that evaluation.feature_tables[*].path exists and is not empty.",
                "If a pseudo_set is configured, confirm it appears in the feature table's pseudo_set column.",
                "Confirm that the grade JSON contains a train split and at least one configured evaluation split.",
            ],
        }
        (out / "SKIPPED.json").write_text(json.dumps(message, indent=2), encoding="utf-8")
        return message

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions = canonicalize_prediction_table(predictions)
    predictions.to_csv(out / f"predictions_{protocol}.csv", index=False)
    metrics = _evaluate_predictions(predictions.dropna(subset=["true_grade", "pred_grade"]), bootstrap_samples, seed)
    metrics.to_csv(out / f"metrics_{protocol}.csv", index=False)
    figure_dir = out / "figures"
    figure_dir.mkdir(exist_ok=True)
    for keys, group in predictions.dropna(subset=["true_grade", "pred_grade"]).groupby(["model_name", "feature_family", "split"], dropna=False):
        model_name, family, split = [str(x) for x in keys]
        try:
            plot_confusion_matrix(
                group["true_grade"].astype(int).to_numpy(),
                group["pred_grade"].astype(int).to_numpy(),
                figure_dir / f"{model_name}_{family}_{split}_confusion.png",
            )
        except Exception:
            pass

    summary = {
        "status": "completed",
        "protocol": protocol,
        "n_predictions": int(len(predictions)),
        "n_metric_rows": int(len(metrics)),
        "predictions": str(out / f"predictions_{protocol}.csv"),
        "metrics": str(out / f"metrics_{protocol}.csv"),
        "diagnostics": diagnostics,
    }
    (out / f"summary_{protocol}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
