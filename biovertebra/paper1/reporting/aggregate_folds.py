from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, roc_auc_score, average_precision_score

from biovertebra.metrics.grading import canonical_metrics


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        path.write_text("No data available.\n", encoding="utf-8")
        return
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _aggregate_tables(dfs: list[pd.DataFrame], group_cols: list[str], output_dir: Path, name: str) -> None:
    if not dfs:
        return
    combined = pd.concat(dfs, ignore_index=True)
    
    # Identify metric columns (numeric, and not in grouping cols or 'fold')
    non_metric_cols = set(group_cols) | {"fold", "protocol", "model_name", "low_support", "is_primary"}
    metric_cols = [col for col in combined.columns if col not in non_metric_cols and pd.api.types.is_numeric_dtype(combined[col])]
    
    rows = []
    for keys, group in combined.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        
        # Keep is_primary if present in group
        if "is_primary" in group.columns:
            row["is_primary"] = bool(group["is_primary"].iloc[0])
            
        row["n_folds"] = int(group["fold"].nunique() if "fold" in group.columns else len(group))
        
        for col in metric_cols:
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            if len(vals) == 0:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_std"] = np.nan
                row[col] = "NaN"
            else:
                mean_val = float(vals.mean())
                std_val = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
                row[f"{col}_mean"] = mean_val
                row[f"{col}_std"] = std_val
                if len(vals) > 1:
                    row[col] = f"{mean_val:.3f} +/- {std_val:.3f}"
                else:
                    row[col] = f"{mean_val:.3f}"
        rows.append(row)
        
    res_df = pd.DataFrame(rows)
    # Order columns nicely: metadata first, then the formatted metrics and raw stats
    flat_cols = []
    for col in metric_cols:
        flat_cols.extend([col, f"{col}_mean", f"{col}_std"])
    ordered_cols = group_cols + (["is_primary"] if "is_primary" in res_df.columns else []) + ["n_folds"] + flat_cols
    res_df = res_df[[col for col in ordered_cols if col in res_df.columns]]
    
    csv_path = output_dir / f"{name}_aggregated.csv"
    res_df.to_csv(csv_path, index=False)
    _write_markdown_table(res_df, output_dir / "markdown" / f"{name}_aggregated.md")
    print(f"Saved aggregated {name} to {csv_path}")


def aggregate_fold_local(root: Path) -> None:
    local_runs_dir = root / "Paper1FoldLocalRuns"
    if not local_runs_dir.exists():
        print(f"Fold local directory not found: {local_runs_dir}. Skipping.")
        return
        
    fold_dirs = sorted(local_runs_dir.glob("fold_*"))
    if not fold_dirs:
        print(f"No fold_* directories found under {local_runs_dir}. Skipping.")
        return
        
    print(f"Aggregating {len(fold_dirs)} fold-local runs...")
    categories = {
        "metrics_overall": ("metrics_holdout_trainval_test.csv", ["dataset_variant", "pseudo_set", "feature_family", "classifier_name"]),
        "metrics_by_task": ("metrics_by_task_holdout_trainval_test.csv", ["dataset_variant", "pseudo_set", "feature_family", "classifier_name", "task"]),
        "metrics_by_grade": ("metrics_by_grade_holdout_trainval_test.csv", ["dataset_variant", "pseudo_set", "feature_family", "classifier_name", "grade"]),
        "metrics_by_region": ("metrics_by_region_holdout_trainval_test.csv", ["dataset_variant", "pseudo_set", "feature_family", "classifier_name", "region"]),
    }
    
    output_dir = local_runs_dir / "aggregated_reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for name, (filename, group_cols) in categories.items():
        dfs = []
        for fdir in fold_dirs:
            fold_idx = fdir.name.replace("fold_", "")
            path = fdir / "04_evaluation" / filename
            if path.exists():
                df = _read_csv(path)
                if not df.empty:
                    df["fold"] = fold_idx
                    dfs.append(df)
        if dfs:
            _aggregate_tables(dfs, group_cols, output_dir, name)


def aggregate_oof_predictions(root: Path) -> None:
    oof_dir = root / "Paper1OutOfFoldRuns"
    pred_path = oof_dir / "04_evaluation" / "predictions_predefined_cv5.csv"
    if not pred_path.exists():
        print(f"OOF predictions file not found: {pred_path}. Skipping.")
        return
        
    print(f"Reading OOF predictions: {pred_path}")
    df = _read_csv(pred_path)
    if df.empty:
        print("Predictions file is empty. Skipping.")
        return
        
    if "fold" not in df.columns:
        print("Column 'fold' not found in predictions. Skipping.")
        return
        
    output_dir = oof_dir / "aggregated_reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    group_cols = ["dataset_variant", "pseudo_set", "feature_family", "classifier_name", "is_primary"]
    # Filter group columns that are present in the df
    group_cols = [col for col in group_cols if col in df.columns]
    
    overall_rows = []
    task_rows = []
    grade_rows = []
    region_rows = []
    
    for keys, model_group in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base_info = dict(zip(group_cols, keys))
        
        # Calculate per fold
        folds = sorted(model_group["fold"].dropna().unique())
        for fold in folds:
            fold_data = model_group[model_group["fold"] == fold].copy()
            if fold_data.empty:
                continue
                
            y_true = fold_data["true_grade"].to_numpy().astype(int)
            y_pred = fold_data["pred_grade"].to_numpy().astype(int)
            
            # Reconstruct probabilities if available
            prob_cols = [f"prob_grade_{i}" for i in range(4)]
            y_score = None
            if all(col in fold_data.columns for col in prob_cols):
                y_score = fold_data[prob_cols].to_numpy(dtype=float)
                if np.isnan(y_score).all():
                    y_score = None
                    
            # 1. Overall
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                metrics = canonical_metrics(y_true, y_pred, y_score)
            overall_rows.append({
                **base_info,
                "fold": fold,
                "qwk": metrics.get("qwk", np.nan),
                "macro_f1": metrics.get("macro_f1", np.nan),
                "balanced_accuracy": metrics.get("balanced_accuracy", np.nan),
                "mae": metrics.get("mae", np.nan),
                "within_1_accuracy": metrics.get("within_1_accuracy", np.nan),
                "accuracy": metrics.get("accuracy", np.nan),
            })
            
            # 2. Grade
            precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2, 3], zero_division=0)
            for g in range(4):
                grade_rows.append({
                    **base_info,
                    "fold": fold,
                    "grade": g,
                    "precision": float(precision[g]),
                    "recall": float(recall[g]),
                    "f1": float(f1[g]),
                    "support": int(support[g])
                })
                
            # 3. Task
            # ge1
            true_ge1 = (y_true >= 1).astype(int)
            pred_ge1 = (y_pred >= 1).astype(int)
            p, r, f, _ = precision_recall_fscore_support(true_ge1, pred_ge1, average="binary", zero_division=0)
            tn1, fp1, fn1, tp1 = confusion_matrix(true_ge1, pred_ge1, labels=[0, 1]).ravel()
            spec1 = float(tn1) / (tn1 + fp1) if (tn1 + fp1) else 0.0
            npv1 = float(tn1) / (tn1 + fn1) if (tn1 + fn1) else 0.0
            
            auroc1, auprc1 = np.nan, np.nan
            if y_score is not None:
                try:
                    y_score_binary1 = y_score[:, 1] + y_score[:, 2] + y_score[:, 3]
                    if len(np.unique(true_ge1)) == 2:
                        auroc1 = float(roc_auc_score(true_ge1, y_score_binary1))
                        auprc1 = float(average_precision_score(true_ge1, y_score_binary1))
                except Exception:
                    pass
            
            task_rows.append({
                **base_info,
                "fold": fold,
                "task": "fracture_ge1",
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "specificity": spec1,
                "npv": npv1,
                "auroc": auroc1,
                "auprc": auprc1,
                "support": int(np.sum(true_ge1))
            })
            
            # ge2
            true_ge2 = (y_true >= 2).astype(int)
            pred_ge2 = (y_pred >= 2).astype(int)
            p, r, f, _ = precision_recall_fscore_support(true_ge2, pred_ge2, average="binary", zero_division=0)
            tn2, fp2, fn2, tp2 = confusion_matrix(true_ge2, pred_ge2, labels=[0, 1]).ravel()
            spec2 = float(tn2) / (tn2 + fp2) if (tn2 + fp2) else 0.0
            npv2 = float(tn2) / (tn2 + fn2) if (tn2 + fn2) else 0.0
            
            auroc2, auprc2 = np.nan, np.nan
            if y_score is not None:
                try:
                    y_score_binary2 = y_score[:, 2] + y_score[:, 3]
                    if len(np.unique(true_ge2)) == 2:
                        auroc2 = float(roc_auc_score(true_ge2, y_score_binary2))
                        auprc2 = float(average_precision_score(true_ge2, y_score_binary2))
                except Exception:
                    pass
                    
            task_rows.append({
                **base_info,
                "fold": fold,
                "task": "fracture_ge2",
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "specificity": spec2,
                "npv": npv2,
                "auroc": auroc2,
                "auprc": auprc2,
                "support": int(np.sum(true_ge2))
            })
            
            # 4. Region
            if "region" in fold_data.columns:
                for reg, reg_group in fold_data.groupby("region"):
                    ry_true = reg_group["true_grade"].to_numpy().astype(int)
                    ry_pred = reg_group["pred_grade"].to_numpy().astype(int)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        rm = canonical_metrics(ry_true, ry_pred)
                    region_rows.append({
                        **base_info,
                        "fold": fold,
                        "region": reg,
                        "qwk": rm.get("qwk", np.nan),
                        "macro_f1": rm.get("macro_f1", np.nan),
                        "balanced_accuracy": rm.get("balanced_accuracy", np.nan),
                        "mae": rm.get("mae", np.nan),
                        "within_1_accuracy": rm.get("within_1_accuracy", np.nan),
                    })

    # Run fold-wise aggregation on computed tables
    _aggregate_tables([pd.DataFrame(overall_rows)] if overall_rows else [], group_cols, output_dir, "metrics_overall")
    _aggregate_tables([pd.DataFrame(task_rows)] if task_rows else [], group_cols + ["task"], output_dir, "metrics_by_task")
    _aggregate_tables([pd.DataFrame(grade_rows)] if grade_rows else [], group_cols + ["grade"], output_dir, "metrics_by_grade")
    _aggregate_tables([pd.DataFrame(region_rows)] if region_rows else [], group_cols + ["region"], output_dir, "metrics_by_region")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate Paper 1 fold-local and out-of-fold evaluation results.")
    parser.add_argument("--root", required=True, help="Path to generated outputs root directory.")
    args = parser.parse_args()
    
    root_path = Path(args.root)
    if not root_path.exists():
        print(f"Error: Output root directory '{root_path}' does not exist.")
        return 1
        
    aggregate_fold_local(root_path)
    aggregate_oof_predictions(root_path)
    print("Aggregation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
