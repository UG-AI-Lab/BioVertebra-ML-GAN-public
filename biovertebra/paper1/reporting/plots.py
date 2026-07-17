from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text))


def generate_plots(out_root: str | Path, save_pdf: bool = True) -> dict:
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    # Set publication-grade scientific styles
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "figure.dpi": 300,
        "savefig.bbox": "tight",
    })

    # Sequential palette indicating fracture progression (teal -> yellow -> orange -> crimson)
    GRADE_COLORS = ["#7fcdbb", "#feb24c", "#f03b20", "#bd0026"]

    root = Path(out_root)
    fig_root = root / "05_figures"
    for sub in ("confusion_matrices", "feature_distributions", "paired_delta", "region_analysis", "case_studies"):
        (fig_root / sub).mkdir(parents=True, exist_ok=True)
    diagnostics = []
    written = []

    # 1. Region Grade Distribution
    manifest = _read(root / "00_audit" / "case_manifest.csv")
    if not manifest.empty and {"region", "true_grade"}.issubset(manifest.columns):
        cases = manifest.drop_duplicates(["dataset_variant", "case_id"] if "dataset_variant" in manifest.columns else ["case_id"])
        counts = cases.groupby(["region", "true_grade"]).size().unstack(fill_value=0)
        counts.reset_index().to_csv(fig_root / "region_analysis" / "grade_distribution_by_region_source.csv", index=False)
        
        fig, ax = plt.subplots(figsize=(5, 4.5))
        counts.plot(kind="bar", stacked=True, color=GRADE_COLORS[:counts.shape[1]], ax=ax, edgecolor="#333333", linewidth=0.5)
        ax.set_xlabel("Region")
        ax.set_ylabel("Cases")
        ax.set_title("Grade Distribution by Region")
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        ax.yaxis.grid(True, linestyle='--', alpha=0.5, color='#e0e0e0')
        ax.set_axisbelow(True)
        plt.xticks(rotation=0)
        
        path = fig_root / "region_analysis" / "grade_distribution_by_region.png"
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        if save_pdf:
            plt.savefig(path.with_suffix(".pdf"))
        plt.close()
        written.append(str(path))

    # 2. Feature Distributions Boxplots
    measurements = _read(root / "03_features" / "measurements.csv")
    features = {
        "real_height_by_grade": "real_height_all",
        "central_rhlv_by_grade": "central_rhlv_max",
        "focal_rhlv_by_grade": "focal_rhlv_max",
        "endplate_rhlv_by_grade": "endplate_rhlv_max",
        "legacy_pre_rhlv_by_grade": "legacy_pre_rhlv",
        "legacy_mid_rhlv_by_grade": "legacy_mid_rhlv",
        "legacy_post_rhlv_by_grade": "legacy_post_rhlv",
    }
    feature_rows = []
    feature_summary_rows = []
    for name, feature in features.items():
        if measurements.empty or feature not in measurements.columns:
            diagnostics.append({"plot": name, "status": "skipped", "reason": "feature_missing"})
            continue
        data = [pd.to_numeric(measurements.loc[measurements["true_grade"] == grade, feature], errors="coerce").dropna() for grade in range(4)]
        if not any(len(values) for values in data):
            diagnostics.append({"plot": name, "status": "skipped", "reason": "no_finite_values"})
            continue
        for grade, values in enumerate(data):
            for value in values:
                feature_rows.append({"plot": name, "feature": feature, "true_grade": grade, "value": float(value)})
            feature_summary_rows.append(
                {
                    "plot": name,
                    "feature": feature,
                    "true_grade": grade,
                    "n": int(len(values)),
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    "median": float(values.median()) if len(values) else np.nan,
                    "q25": float(values.quantile(0.25)) if len(values) else np.nan,
                    "q75": float(values.quantile(0.75)) if len(values) else np.nan,
                    "iqr": float(values.quantile(0.75) - values.quantile(0.25)) if len(values) else np.nan,
                }
            )
        
        fig, ax = plt.subplots(figsize=(5, 4))
        bp = ax.boxplot(data, patch_artist=True,
                        medianprops=dict(color="#bd0026", linewidth=1.5),
                        boxprops=dict(facecolor="white", color="#333333", linewidth=0.8),
                        whiskerprops=dict(color="#333333", linewidth=0.8),
                        capprops=dict(color="#333333", linewidth=0.8),
                        flierprops=dict(marker='o', markerfacecolor='#e0e0e0', markeredgecolor='#999999', markersize=4, linestyle='none'))
        
        # Color each box according to sequential severity
        for patch, color in zip(bp['boxes'], GRADE_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
            patch.set_edgecolor("#333333")
            
        ax.set_xticklabels(["0", "1", "2", "3"])
        ax.set_xlabel("True Grade")
        ax.set_ylabel(feature.replace("_", " ").title())
        ax.set_title(feature.replace("_", " ").title())
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        ax.yaxis.grid(True, linestyle='--', alpha=0.5, color='#e0e0e0')
        ax.set_axisbelow(True)
        
        path = fig_root / "feature_distributions" / f"{name}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        if save_pdf:
            plt.savefig(path.with_suffix(".pdf"))
        plt.close()
        written.append(str(path))
        
    pd.DataFrame(feature_rows).to_csv(fig_root / "feature_distributions" / "feature_distribution_source_long.csv", index=False)
    pd.DataFrame(feature_summary_rows).to_csv(fig_root / "feature_distributions" / "feature_distribution_summary.csv", index=False)

    # 3. Confusion Matrices
    confusion_rows = []
    for pred_path in sorted((root / "04_evaluation").glob("predictions_*.csv")):
        predictions = _read(pred_path)
        if predictions.empty:
            continue
        protocol = pred_path.stem.replace("predictions_", "")
        group_cols = ["model_name", "classifier_name", "pseudo_set"]
        for keys, group in predictions.groupby(group_cols, dropna=False):
            y_true = group["true_grade"].astype(int)
            y_pred = group["pred_grade"].astype(int)
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
            for true_grade in range(4):
                row_total = int(cm[true_grade, :].sum())
                for pred_grade in range(4):
                    confusion_rows.append(
                        {
                            "protocol": protocol,
                            "model_name": keys[0],
                            "classifier_name": keys[1],
                            "pseudo_set": keys[2],
                            "true_grade": true_grade,
                            "pred_grade": pred_grade,
                            "count": int(cm[true_grade, pred_grade]),
                            "row_fraction": float(cm[true_grade, pred_grade] / row_total) if row_total else 0.0,
                        }
                    )
            
            fig, ax = plt.subplots(figsize=(4.5, 4.5))
            disp = ConfusionMatrixDisplay(cm, display_labels=[0, 1, 2, 3])
            disp.plot(values_format="d", colorbar=False, ax=ax, cmap=plt.cm.Blues)
            
            title = " ".join(str(value) for value in keys if value)
            ax.set_title(title.replace("_", " ").title(), fontsize=9)
            name = "_".join(_safe_name(value) for value in keys)
            path = fig_root / "confusion_matrices" / f"{name}_{pred_path.stem.replace('predictions_', '')}.png"
            plt.tight_layout()
            plt.savefig(path, dpi=300)
            if save_pdf:
                plt.savefig(path.with_suffix(".pdf"))
            plt.close()
            written.append(str(path))
    pd.DataFrame(confusion_rows).to_csv(fig_root / "confusion_matrices" / "confusion_matrix_source_long.csv", index=False)

    # 4. Region Subgroup Analysis
    region_tables = [pd.read_csv(path) for path in sorted((root / "04_evaluation").glob("metrics_by_region_*.csv")) if path.exists()]
    region = pd.concat(region_tables, ignore_index=True) if region_tables else pd.DataFrame()
    if not region.empty and {"region", "qwk"}.issubset(region.columns):
        primary = region[region["is_primary"].astype(bool)] if "is_primary" in region.columns else region
        summary = primary.groupby("region")["qwk"].median()
        summary.reset_index(name="median_qwk").to_csv(fig_root / "region_analysis" / "thoracic_lumbar_metrics_source.csv", index=False)
        
        fig, ax = plt.subplots(figsize=(4.5, 4))
        summary.plot(kind="bar", ax=ax, color=["#1f77b4", "#ff7f0e"][:len(summary)], edgecolor="#333333", linewidth=0.5, width=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#cccccc')
        ax.spines['bottom'].set_color('#cccccc')
        ax.yaxis.grid(True, linestyle='--', alpha=0.5, color='#e0e0e0')
        ax.set_axisbelow(True)
        ax.set_ylabel("Median QWK")
        ax.set_xlabel("Region")
        ax.set_title("Region Analysis")
        plt.xticks(rotation=0)
        
        path = fig_root / "region_analysis" / "thoracic_lumbar_metrics.png"
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        if save_pdf:
            plt.savefig(path.with_suffix(".pdf"))
        plt.close()
        written.append(str(path))

    # 5. Paired Comparisions Delta Barplot
    paired_tables = [pd.read_csv(path) for path in sorted((root / "04_evaluation").glob("paired_comparisons_*.csv")) if path.exists()]
    paired = pd.concat(paired_tables, ignore_index=True) if paired_tables else pd.DataFrame()
    if not paired.empty and "delta_b_minus_a" in paired.columns:
        completed = paired[paired["status"].astype(str).eq("completed")] if "status" in paired else paired
        if not completed.empty:
            completed.to_csv(fig_root / "paired_delta" / "paired_delta_source.csv", index=False)
            
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            labels = completed["comparison"].astype(str) + ":" + completed["metric"].astype(str)
            values = completed["delta_b_minus_a"].astype(float)
            
            # Green for positive improvements, Red for decreases
            colors = ["#2ca02c" if val >= 0 else "#d62728" for val in values]
            ax.bar(np.arange(len(completed)), values, color=colors, width=0.5, edgecolor="#333333", linewidth=0.5)
            ax.axhline(0, color="#666666", linewidth=0.8, linestyle="-")
            
            plt.xticks(np.arange(len(completed)), labels, rotation=35, ha="right")
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#cccccc')
            ax.spines['bottom'].set_color('#cccccc')
            ax.yaxis.grid(True, linestyle='--', alpha=0.5, color='#e0e0e0')
            ax.set_axisbelow(True)
            ax.set_ylabel("Delta (B - A)")
            ax.set_title("Fused vs. Real Height Delta")
            
            path = fig_root / "paired_delta" / "fused_vs_real_height_delta.png"
            plt.tight_layout()
            plt.savefig(path, dpi=300)
            if save_pdf:
                plt.savefig(path.with_suffix(".pdf"))
            plt.close()
            written.append(str(path))

    pd.DataFrame(diagnostics).to_csv(fig_root / "plot_diagnostics.csv", index=False)
    return {"n_figures": int(len(written)), "figures": written, "diagnostics": diagnostics}
