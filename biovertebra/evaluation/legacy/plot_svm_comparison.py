"""
plot_svm_comparison.py
======================
Auto-discovers all eval_runs, picks the latest SVM result per run/stage,
parses metrics, and produces professional comparison plots.

Usage
-----
  # Scan all run_* folders and plot immediately (default):
  python plot_svm_comparison.py

  # Scan only -- write a config JSON you can inspect / edit, then exit:
  python plot_svm_comparison.py --scan-only
  python plot_svm_comparison.py --scan-only --save-config my_selection.json

  # Plot from a previously saved (and possibly hand-edited) config:
  python plot_svm_comparison.py --from-config my_selection.json

  # Recreate only Figure 5 from previously exported Figure 5 data:
  python plot_svm_comparison.py --figure5-from-data svm_plots_xxx/05_heatmap_summary_data_ranked.csv

  # Override the base directory:
  python plot_svm_comparison.py --base /other/path/to/eval_runs

  # Override the output directory (default: svm_plots_YYYYMMDD_HHMMSS/):
  python plot_svm_comparison.py --outdir my_plots

    # Save both PNG and PDF files:
    python plot_svm_comparison.py --save-pdf
    python plot_svm_comparison.py --save-formats png,pdf

    # Generate only a paper-ready subset of figures (+ caption manifest):
    python plot_svm_comparison.py --paper-pack --save-pdf

    # Control labels/style in 08_majority_minority_tradeoff:
    python plot_svm_comparison.py --mm-label-mode topk --mm-topk 12 --mm-point-encoding color-shape

    # Recommended paper command (readable IDs + stage-aware style + zoom):
    python plot_svm_comparison.py --paper-pack --mm-point-encoding color-shape --mm-label-mode all --mm-axis-mode tight --save-pdf

    # Alternative (cleaner when many points):
    python plot_svm_comparison.py --paper-pack --mm-point-encoding color-shape --mm-label-mode topk --mm-topk 12 --mm-axis-mode tight --save-pdf

    # Scan all top-level folders instead of only run_*:
    python plot_svm_comparison.py --scan-only --run-dir-glob "*"

    # Example for other structures (e.g., SRUNET* folders and custom stage names):
    python plot_svm_comparison.py --scan-only --run-dir-glob "SRUNET*" --stage-dir-globs "svm*,fake1*,Fake_stage*"

Config JSON schema
------------------
{
  "base_dir": "<absolute path>",
  "scanned_at": "<ISO timestamp>",
    "scan_rules": {
        "run_dir_glob": "run_*",
        "stage_dir_globs": ["Fake_stage1_target_only", "Fake_stage2_final"]
    },
  "entries": [
    {
      "label":   "ngf64_latest / s1",   // display name (edit freely)
      "file":    "/abs/path/to/svm.txt", // the result file to read
      "enabled": true,                   // set false to exclude from plots
      "run_dir": "run_20260206_...",     // informational only
      "stage":   "Fake_stage1_..."       // informational only
    },
    ...
  ]
}

Outputs now include ranked recall plots for Grade 0, 1, 2, and 3, plus
additional imbalance-focused plots (class distribution and majority-minority trade-off).
Figure 5 now also exports reusable ranked data:
  - 05_heatmap_summary_data_ranked.csv
  - 05_heatmap_summary_data_ranked.json
"""

from __future__ import annotations

import warnings

warnings.warn(
    "plot_svm_comparison.py is legacy and does not support the current report style. "
    "Use it only as a reference for future metric reporting adjustments.",
    DeprecationWarning,
    stacklevel=2
)

import argparse
import fnmatch
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ──────────────────────────────────────────────────────────────
# DEFAULTS  (override via CLI flags)
# ──────────────────────────────────────────────────────────────

DEFAULT_BASE_DIR    = Path(__file__).parent
DEFAULT_CONFIG_NAME = "svm_scan_config.json"

STAGE_DIRS = ["Fake_stage1_target_only", "Fake_stage2_final"]
STAGE_LABELS = {
    "Fake_stage1_target_only": "s1",
    "Fake_stage2_final":       "s2",
}

GLOBAL_METRICS = ["Accuracy", "Macro-P", "Macro-R", "Macro-F1"]
NUM_CLASSES    = 4   # Grade 0, 1, 2, 3
OUTPUT_FORMATS = ["png"]


def setup_plot_theme() -> None:
    """Single visual style for all generated figures."""
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "axes.facecolor": "#fcfcfc",
            "figure.facecolor": "white",
            "axes.edgecolor": "#bcbcbc",
            "grid.color": "#d9d9d9",
            "grid.alpha": 0.45,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.titlesize": 14,
        },
    )

# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare SVM evaluation results across run_* folders.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--base", metavar="DIR", default=None,
        help="Root directory containing run_* folders (default: script's own directory).",
    )
    p.add_argument(
        "--scan-only", action="store_true",
        help="Scan and write a config JSON, then exit without plotting.",
    )
    p.add_argument(
        "--save-config", metavar="FILE", default=None,
        help="Path for the saved config JSON (used with --scan-only or as default scan output).",
    )
    p.add_argument(
        "--from-config", metavar="FILE", default=None,
        help="Skip scanning; read entries from a previously saved config JSON.",
    )
    p.add_argument(
        "--outdir", metavar="DIR", default=None,
        help="Output directory for plots (default: svm_plots_YYYYMMDD_HHMMSS/ next to script).",
    )
    p.add_argument(
        "--save-formats", metavar="CSV", default="png",
        help=(
            "Comma-separated output formats for plots (default: png). "
            "Examples: 'png,pdf' or 'pdf'."
        ),
    )
    p.add_argument(
        "--save-pdf", action="store_true",
        help="Also export every plot as PDF (equivalent to adding pdf to --save-formats).",
    )
    p.add_argument(
        "--paper-pack", action="store_true",
        help=(
            "Generate only a curated publication-ready subset of figures "
            "instead of the full plot set."
        ),
    )
    p.add_argument(
        "--figure5-from-data", metavar="FILE", default=None,
        help=(
            "Recreate only Figure 5 heatmap from a previously saved Figure 5 dataset "
            "(CSV or JSON) and exit."
        ),
    )
    p.add_argument(
        "--mm-label-mode", choices=["all", "topk", "none"], default="all",
        help=(
            "Label mode for 08_majority_minority_tradeoff: all=label all points, "
            "topk=label only top-K minority recall points, none=no ID labels."
        ),
    )
    p.add_argument(
        "--mm-topk", type=int, default=12,
        help="Number of points to label when --mm-label-mode=topk (default: 12).",
    )
    p.add_argument(
        "--mm-point-encoding",
        choices=["uniform", "color", "shape", "color-shape"],
        default="color-shape",
        help=(
            "Visual encoding for points in 08_majority_minority_tradeoff: "
            "uniform, color, shape, or color-shape."
        ),
    )
    p.add_argument(
        "--mm-axis-mode",
        choices=["fixed", "auto", "tight"],
        default="auto",
        help=(
            "Axis range mode for 08_majority_minority_tradeoff: "
            "fixed=[0,1], auto=data-aware with moderate padding, tight=data-aware with small padding."
        ),
    )
    p.add_argument(
        "--run-dir-glob", metavar="GLOB", default="run_*",
        help=(
            "Glob for top-level run folders under --base (default: run_*). "
            "Use '*' to scan all folders."
        ),
    )
    p.add_argument(
        "--stage-dir-globs", metavar="CSV_GLOBS", default=",".join(STAGE_DIRS),
        help=(
            "Comma-separated glob patterns for stage folders inside each run folder. "
            "Default: Fake_stage1_target_only,Fake_stage2_final. "
            "Example: 'Fake_stage*,svm*,fake1*'."
        ),
    )
    p.add_argument(
        "--sort-01", action="store_true",
        help="Sort the bars in the 01 global metric plots by score (best first).",
    )
    return p


# ──────────────────────────────────────────────────────────────
# DISCOVERY
# ──────────────────────────────────────────────────────────────

def _latest_txt_in_subfolders(stage_dir: Path, prefix: str) -> Path | None:
    """Return the .txt inside the most-recent subfolder whose name starts with *prefix*."""
    folders = sorted(
        [d for d in stage_dir.iterdir() if d.is_dir() and d.name.lower().startswith(prefix)],
        key=lambda d: d.name,
        reverse=True,
    )
    for folder in folders:
        txts = sorted(folder.glob("*.txt"))
        if txts:
            return txts[-1]   # latest by name if multiple
    return None


def find_latest_svm_txt(stage_dir: Path) -> Path | None:
    """
    Fallback priority (highest -> lowest):
      1. Latest  svm_YYYYMMDD_*  subfolder  -> its .txt
      2. Latest  eval_YYYYMMDD_* subfolder  -> its .txt  (multi-method file; SVM section parsed)
      3. Legacy flat  SVM_results_*.txt / svm_*.txt  directly in stage_dir
    """
    # 1. svm_* subfolders
    result = _latest_txt_in_subfolders(stage_dir, "svm_")
    if result:
        return result

    # 2. eval_* subfolders
    result = _latest_txt_in_subfolders(stage_dir, "eval_")
    if result:
        return result

    # 3. legacy flat files
    for pattern in ("SVM_results_*.txt", "svm_*.txt"):
        candidates = sorted(stage_dir.glob(pattern), key=lambda p: p.name, reverse=True)
        if candidates:
            return candidates[0]

    return None


def make_short_label(run_dir_name: str, stage_dir_name: str) -> str:
    """
    'run_20260206_162154_ngf64_latest' + 'Fake_stage1_target_only'
    -> 'ngf64_latest / s1'
    """
    name = run_dir_name
    name = re.sub(r"^run_", "", name)
    name = re.sub(r"^\d{8}_\d{6}_?", "", name)
    name = name.strip("_") or run_dir_name
    stage_tag = STAGE_LABELS.get(stage_dir_name, stage_dir_name)
    return f"{name} / {stage_tag}"


def parse_csv_globs(raw: str) -> list[str]:
    """Parse comma-separated glob string into a cleaned list."""
    values = [v.strip() for v in raw.split(",") if v.strip()]
    return values if values else list(STAGE_DIRS)


def parse_output_formats(raw: str, add_pdf: bool) -> list[str]:
    """Parse and validate output formats for figure export."""
    allowed = {"png", "pdf", "svg"}
    values = [v.strip().lower() for v in raw.split(",") if v.strip()]
    if not values:
        values = ["png"]
    if add_pdf and "pdf" not in values:
        values.append("pdf")
    invalid = [v for v in values if v not in allowed]
    if invalid:
        raise ValueError(
            f"Unsupported --save-formats value(s): {', '.join(invalid)}. Allowed: png,pdf,svg"
        )
    return values


def _list_run_dirs(base_dir: Path, run_glob: str) -> list[Path]:
    return sorted(
        [d for d in base_dir.iterdir() if d.is_dir() and fnmatch.fnmatch(d.name, run_glob)],
        key=lambda d: d.name,
    )


def _list_stage_dirs(run_dir: Path, stage_globs: list[str]) -> list[Path]:
    """Return stage dirs in pattern order (deduplicated)."""
    found: list[Path] = []
    seen: set[str] = set()
    direct_subdirs = [d for d in run_dir.iterdir() if d.is_dir()]

    for pattern in stage_globs:
        matches = sorted(
            [d for d in direct_subdirs if fnmatch.fnmatch(d.name, pattern)],
            key=lambda d: d.name,
        )
        for match in matches:
            key = str(match)
            if key in seen:
                continue
            seen.add(key)
            found.append(match)
    return found


def scan_entries(base_dir: Path, run_glob: str, stage_globs: list[str]) -> list[dict]:
    """
    Walk selected run directories -> selected stage directories and return config entries.
    """
    run_dirs = _list_run_dirs(base_dir, run_glob)
    if not run_dirs:
        raise FileNotFoundError(
            f"No folders matched run glob '{run_glob}' in {base_dir}"
        )

    entries = []
    for run_dir in run_dirs:
        stage_dirs = _list_stage_dirs(run_dir, stage_globs)
        if not stage_dirs:
            continue

        for stage_dir in stage_dirs:
            stage_dir_name = stage_dir.name
            txt = find_latest_svm_txt(stage_dir)
            if txt is None:
                print(f"  [SKIP] No result file in {stage_dir.relative_to(base_dir)}")
                continue
            label = make_short_label(run_dir.name, stage_dir_name)
            entries.append({
                "label":   label,
                "file":    str(txt),
                "enabled": True,
                "run_dir": run_dir.name,
                "stage":   stage_dir_name,
            })
            print(f"  [FOUND] {label:50s} <- {txt.parent.name}/{txt.name}")
    return entries


def save_config(
    entries: list[dict],
    base_dir: Path,
    path: Path,
    run_glob: str,
    stage_globs: list[str],
) -> None:
    payload = {
        "base_dir":   str(base_dir),
        "scanned_at": datetime.now().isoformat(timespec="seconds"),
        "scan_rules": {
            "run_dir_glob": run_glob,
            "stage_dir_globs": stage_globs,
        },
        "entries":    entries,
    }
    path.write_text(json.dumps(payload, indent=2))
    print(f"\nConfig Saved -> {path}")
    print("Set  \"enabled\": false  on any entry you want to exclude, then run:")
    print(f"  python {Path(__file__).name} --from-config {path.name}\n")


def load_config(path: Path) -> tuple[list[dict], Path]:
    """Returns (entries, base_dir)."""
    payload  = json.loads(path.read_text())
    entries  = payload["entries"]
    base_dir = Path(payload.get("base_dir", DEFAULT_BASE_DIR))
    return entries, base_dir


# ──────────────────────────────────────────────────────────────
# PARSING
# ──────────────────────────────────────────────────────────────

def _parse_cm_and_metrics(block: str, source_name: str) -> dict | None:
    """Parse one text block (either full file or a method section) for CM + metrics."""
    cm_match = re.search(r"Confusion matrix:\s*\n(\[\[.*?\]\])", block, re.DOTALL)
    if not cm_match:
        return None
    cm_str = cm_match.group(1)
    try:
        flat = np.fromstring(
            cm_str.replace("[", " ").replace("]", " "),
            dtype=int, sep=" ",
        )
        if len(flat) == 0:
            raise ValueError("empty")
        n = int(round(np.sqrt(len(flat))))
        if n * n != len(flat):
            raise ValueError(f"{len(flat)} elements not a perfect square")
        cm = flat.reshape(n, n)
    except Exception as e:
        print(f"  [SKIP] CM parse error in {source_name}: {e}")
        return None

    def grab(pattern):
        m = re.search(pattern, block)
        return float(m.group(1)) if m else None

    return {
        "cm":       cm,
        "Accuracy": grab(r"Accuracy=([\d.]+)"),
        "Macro-P":  grab(r"Macro-P=([\d.]+)"),
        "Macro-R":  grab(r"Macro-R=([\d.]+)"),
        "Macro-F1": grab(r"Macro-F1=([\d.]+)"),
    }


def parse_svm_file(file_path: Path) -> dict | None:
    """
    Parses an SVM result file.
    - For multi-method eval_*.txt files the [SVM] section is used exclusively.
    - For plain svm_*.txt files the whole content is used.
    Returns dict with keys: file, cm, Accuracy, Macro-P, Macro-R, Macro-F1  or None.
    """
    try:
        content = file_path.read_text(errors="ignore")
    except OSError as e:
        print(f"  [SKIP] Cannot read {file_path}: {e}")
        return None

    # Multi-method files have section headers like "== [SVM] Eval: …"
    svm_section_match = re.search(
        r"==\s*\[SVM\].*?(?=\n==\s*\[|\Z)", content, re.DOTALL | re.IGNORECASE
    )
    block = svm_section_match.group(0) if svm_section_match else content

    result = _parse_cm_and_metrics(block, file_path.name)
    if result is None:
        print(f"  [SKIP] No confusion matrix found in {file_path.name}")
        return None

    result["file"] = file_path
    return result


# ──────────────────────────────────────────────────────────────
# DERIVED METRICS
# ──────────────────────────────────────────────────────────────

def per_class_metrics(cm: np.ndarray):
    """Returns (precision, recall, f1) -- one value per class."""
    tp  = np.diag(cm).astype(float)
    fps = cm.sum(axis=0).astype(float) - tp
    fns = cm.sum(axis=1).astype(float) - tp
    prec   = np.divide(tp, tp + fps, out=np.zeros_like(tp), where=(tp + fps) > 0)
    recall = np.divide(tp, tp + fns, out=np.zeros_like(tp), where=(tp + fns) > 0)
    f1     = np.divide(2 * prec * recall, prec + recall,
                       out=np.zeros_like(tp), where=(prec + recall) > 0)
    return prec, recall, f1


def binary_metrics(cm: np.ndarray):
    """
    Collapse to 2 classes: class 0 = healthy, classes 1..N = fractured.
    Returns (precision, sensitivity/recall, f1, specificity).
    """
    tn = float(cm[0, 0])
    fp = float(np.sum(cm[0, 1:]))
    fn = float(np.sum(cm[1:, 0]))
    tp = float(np.sum(cm[1:, 1:]))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return prec, rec, f1, spec


# ──────────────────────────────────────────────────────────────
# BUILD DATAFRAMES
# ──────────────────────────────────────────────────────────────

def build_dataframes(entries: list[dict]):
    """
    Parse each enabled entry and return
    (df_global, df_class, df_binary, df_support, hue_order).
    hue_order preserves the scan/config order of enabled entries.
    """
    global_rows = []
    class_rows  = []
    binary_rows = []
    support_rows = []
    hue_order   = []

    for entry in entries:
        if not entry.get("enabled", True):
            print(f"  [SKIP] disabled in config: {entry['label']}")
            continue

        file_path = Path(entry["file"])
        if not file_path.exists():
            print(f"  [SKIP] file not found: {file_path}")
            continue

        d = parse_svm_file(file_path)
        if d is None:
            continue

        label = entry["label"]
        print(f"  [OK]  {label:50s}  <- {file_path.parent.name}/{file_path.name}")
        hue_order.append(label)

        global_rows.append({
            "Run":     label,
            "run_dir": entry.get("run_dir", ""),
            "stage":   entry.get("stage", ""),
            **{k: d[k] for k in GLOBAL_METRICS},
        })

        _, recall, _ = per_class_metrics(d["cm"])
        row_sums = d["cm"].sum(axis=1).astype(float)
        total = float(row_sums.sum()) if float(row_sums.sum()) > 0 else 1.0
        for g in range(min(NUM_CLASSES, len(recall))):
            class_rows.append({"Run": label, "Grade": g, "Recall": recall[g]})
            support_rows.append({
                "Run": label,
                "Grade": g,
                "Count": row_sums[g],
                "Proportion": row_sums[g] / total,
            })

        prec, rec, f1, spec = binary_metrics(d["cm"])
        binary_rows.append({
            "Run":                label,
            "Binary Precision":   prec,
            "Binary Sensitivity": rec,
            "Binary F1":          f1,
            "Binary Specificity": spec,
        })

    return (
        pd.DataFrame(global_rows),
        pd.DataFrame(class_rows),
        pd.DataFrame(binary_rows),
        pd.DataFrame(support_rows),
        hue_order,
    )


def build_summary_table(df_global: pd.DataFrame, df_binary: pd.DataFrame,
                        df_class: pd.DataFrame) -> pd.DataFrame:
    """
    Build a run-level summary table and rank runs by multiclass quality.
    Ranking priority:
      1) MultiClassScore (weighted blend)
      2) Macro-F1
      3) Macro-R
      4) Accuracy
    """
    grade_pivot = (
        df_class.pivot(index="Run", columns="Grade", values="Recall")
        .rename(columns={g: f"Grade {g} Recall" for g in range(NUM_CLASSES)})
    )
    summary = (
        df_global.set_index("Run")[GLOBAL_METRICS]
        .join(df_binary.set_index("Run"))
        .join(grade_pivot)
    )

    # Multiclass-first ranking score for model selection in paper tables.
    summary["MultiClassScore"] = (
        (0.70 * summary["Macro-F1"]) +
        (0.20 * summary["Macro-R"]) +
        (0.10 * summary["Accuracy"])
    )

    summary = summary.assign(_RunName=summary.index.astype(str)).sort_values(
        by=["MultiClassScore", "Macro-F1", "Macro-R", "Accuracy", "_RunName"],
        ascending=[False, False, False, False, True],
    )
    summary = summary.drop(columns=["_RunName"])
    summary["Rank"] = np.arange(1, len(summary) + 1, dtype=int)
    return summary


def save_figure5_data(summary: pd.DataFrame, out_dir: Path) -> tuple[Path, Path]:
    """
    Save reusable Figure 5 data sorted by best multiclass models.
    Includes ranking columns so top-model selection is straightforward.
    """
    out_cols = (
        ["Rank", "MultiClassScore"] +
        GLOBAL_METRICS +
        ["Binary Precision", "Binary Sensitivity", "Binary F1", "Binary Specificity"] +
        [f"Grade {g} Recall" for g in range(NUM_CLASSES)]
    )
    available_cols = [c for c in out_cols if c in summary.columns]
    fig5_df = summary[available_cols].round(6).copy()

    csv_path = out_dir / "05_heatmap_summary_data_ranked.csv"
    json_path = out_dir / "05_heatmap_summary_data_ranked.json"

    fig5_df.to_csv(csv_path, index=True, index_label="Run")
    fig5_df.reset_index().rename(columns={"index": "Run"}).to_json(
        json_path, orient="records", indent=2
    )
    print(f"  Saved -> {csv_path.name}")
    print(f"  Saved -> {json_path.name}")
    return csv_path, json_path


def load_figure5_data(path: Path) -> pd.DataFrame:
    """Load Figure 5 dataset from CSV or JSON and return DataFrame indexed by Run."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        df = pd.read_json(path)
    else:
        raise ValueError(f"Unsupported --figure5-from-data file type: {path.suffix}")

    if "Run" not in df.columns:
        raise ValueError("Figure 5 data must include a 'Run' column.")
    return df.set_index("Run")


# ──────────────────────────────────────────────────────────────
# PLOTTING HELPERS
# ──────────────────────────────────────────────────────────────

def _bar_label(ax, fontsize=7.5, fmt="%.3f"):
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, padding=2, fontsize=fontsize)


def _legend_outside(ax, **kwargs):
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left",
              borderaxespad=0, framealpha=0.85, **kwargs)


def _finalize(fig, path: Path):
    fig.tight_layout()
    for ext in OUTPUT_FORMATS:
        save_path = path.with_suffix(f".{ext}")
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved -> {save_path.name}")
    plt.close(fig)


def _simple_repel_texts(ax, texts: list, anchors_xy: list[tuple[float, float]], max_iter: int = 200) -> None:
    """
    Lightweight text-overlap reduction in display space.
    Moves labels apart iteratively and gently pulls each one toward its anchor.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    anchors_disp = [ax.transData.transform((x, y)) for x, y in anchors_xy]

    for _ in range(max_iter):
        moved = False
        bboxes = [t.get_window_extent(renderer=renderer).expanded(1.08, 1.15) for t in texts]

        # Pairwise repulsion for overlapping labels.
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if not bboxes[i].overlaps(bboxes[j]):
                    continue

                ci = np.array([(bboxes[i].x0 + bboxes[i].x1) * 0.5, (bboxes[i].y0 + bboxes[i].y1) * 0.5])
                cj = np.array([(bboxes[j].x0 + bboxes[j].x1) * 0.5, (bboxes[j].y0 + bboxes[j].y1) * 0.5])
                delta = ci - cj
                norm = np.linalg.norm(delta)
                if norm < 1e-6:
                    delta = np.array([1.0, 0.0])
                    norm = 1.0
                direction = delta / norm
                push = 1.8

                for idx, sign in ((i, 1.0), (j, -1.0)):
                    x, y = texts[idx].get_position()
                    xd, yd = ax.transData.transform((x, y))
                    xd += sign * direction[0] * push
                    yd += sign * direction[1] * push
                    x_new, y_new = inv.transform((xd, yd))
                    texts[idx].set_position((x_new, y_new))
                moved = True

        # Gentle spring back toward anchor (keeps labels near their points).
        for idx, text in enumerate(texts):
            x, y = text.get_position()
            xd, yd = ax.transData.transform((x, y))
            xa, ya = anchors_disp[idx]
            vec = np.array([xa - xd, ya - yd])
            dist = np.linalg.norm(vec)
            if dist > 28.0:
                step = vec / max(dist, 1e-6) * 1.5
                xd += step[0]
                yd += step[1]
                x_new, y_new = inv.transform((xd, yd))
                text.set_position((x_new, y_new))
                moved = True

        if not moved:
            break
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()


def _nudge_labels_from_edges(ax, texts: list, anchors_xy: list[tuple[float, float]]) -> None:
    """Nudge labels away from plot edges; prefer left/up in bottom-right region."""
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_span = max(x_max - x_min, 1e-9)
    y_span = max(y_max - y_min, 1e-9)

    right_thr = x_max - 0.10 * x_span
    left_thr = x_min + 0.06 * x_span
    low_thr = y_min + 0.12 * y_span
    high_thr = y_max - 0.08 * y_span

    dx = 0.030 * x_span
    dy = 0.030 * y_span

    for text, (xa, ya) in zip(texts, anchors_xy):
        xt, yt = text.get_position()

        # Keep labels away from boundaries.
        if xt > right_thr:
            xt -= dx
        if xt < left_thr:
            xt += dx
        if yt < low_thr:
            yt += dy
        if yt > high_thr:
            yt -= dy

        # Explicit preference for bottom-right points: move label left/up.
        if xa > (x_min + 0.70 * x_span) and ya < (y_min + 0.35 * y_span):
            xt -= 1.25 * dx
            yt += 0.75 * dy

        text.set_position((xt, yt))


def _enforce_min_anchor_distance(ax, texts: list, anchors_xy: list[tuple[float, float]], min_px: float = 13.0) -> None:
    """Ensure each label stays at least *min_px* away from its anchor point in display space."""
    inv = ax.transData.inverted()
    for text, (xa, ya) in zip(texts, anchors_xy):
        p_anchor = np.array(ax.transData.transform((xa, ya)), dtype=float)
        xt, yt = text.get_position()
        p_text = np.array(ax.transData.transform((xt, yt)), dtype=float)
        vec = p_text - p_anchor
        dist = np.linalg.norm(vec)
        if dist < 1e-6:
            vec = np.array([1.0, -1.0])
            dist = np.linalg.norm(vec)
        if dist < min_px:
            p_text = p_anchor + (vec / dist) * min_px
            x_new, y_new = inv.transform(p_text)
            text.set_position((x_new, y_new))


def _stage_from_run_label(run_label: str) -> str:
    """Extract stage token from labels like 'name / s1' -> 's1'."""
    parts = [p.strip() for p in run_label.split("/")]
    return parts[-1] if parts else run_label


def _base_model_from_run_label(run_label: str) -> str:
    """Extract base model token from labels like 'name / s1' -> 'name'."""
    parts = [p.strip() for p in run_label.split("/")]
    return parts[0] if parts else run_label


def _ranked_bar(values: pd.Series, title: str, ylabel: str, path: Path,
                cmap_name: str = "RdYlGn") -> None:
    """
    Generic ranked bar chart (best -> worst, green -> red).
    *values* is a Series with run labels as index.
    """
    s = values.sort_values(ascending=False).dropna()
    n = len(s)
    if n == 0:
        return
    cmap   = plt.get_cmap(cmap_name)
    colors = [cmap(i / max(n - 1, 1)) for i in range(n - 1, -1, -1)]
    fig, ax = plt.subplots(figsize=(max(10, 0.55 * n), 5))
    bars = ax.bar(range(n), s.values, color=colors, edgecolor="0.3", linewidth=0.6)
    ax.set_xticks(range(n))
    ax.set_xticklabels(s.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=14, weight="bold", pad=12)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8)
    _finalize(fig, path)


def _annotate_grouped_metric_bars(ax, run_order: list[str], run_id_map: dict[str, int]) -> None:
    """Apply compact ID-at-bottom and value-at-top labels for grouped hue bars."""
    for ridx, run in enumerate(run_order):
        if ridx >= len(ax.containers):
            continue
        container = ax.containers[ridx]
        run_id = run_id_map[run]
        for bar in container:
            x_mid = bar.get_x() + bar.get_width() / 2.0
            ax.text(
                x_mid,
                0.012,
                f"{run_id:02d}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="black",
                bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.85},
                clip_on=True,
            )

    for ridx, _ in enumerate(run_order):
        if ridx >= len(ax.containers):
            continue
        container = ax.containers[ridx]
        for bar in container:
            v = float(bar.get_height())
            txt = f"{v:.3f}"
            if 0 <= v < 1:
                txt = txt[1:]
            x_mid = bar.get_x() + bar.get_width() / 2.0
            y = min(v + 0.008 + (0.003 if (ridx % 2) else 0.0), 1.02)
            ax.text(x_mid, y, txt, ha="center", va="bottom", fontsize=6.2, color="black")


# ──────────────────────────────────────────────────────────────
# INDIVIDUAL PLOTS
# ──────────────────────────────────────────────────────────────

def plot_global_grouped(df: pd.DataFrame, palette, hue_order, out_dir: Path, sort_01: bool = False):
    """Global metric barplots as 4 separate figures + one merged 2x2 panel."""
    melt = df.melt(
        id_vars=["Run"],
        value_vars=GLOBAL_METRICS,
        var_name="Metric",
        value_name="Score",
    )
    run_id_map = {run: idx + 1 for idx, run in enumerate(hue_order)}

    metric_slug = {
        "Accuracy": "accuracy",
        "Macro-P": "macro_p",
        "Macro-R": "macro_r",
        "Macro-F1": "macro_f1",
    }

    # 4 separate figures (one per metric), same style.
    for metric in GLOBAL_METRICS:
        sub = melt[melt["Metric"] == metric]
        current_order = hue_order
        if sort_01:
            current_order = sub.sort_values("Score", ascending=False)["Run"].tolist()
        fig_w = max(10, 0.55 * len(hue_order))
        fig, ax = plt.subplots(figsize=(fig_w, 6))
        sns.barplot(
            data=sub,
            x="Metric",
            y="Score",
            hue="Run",
            hue_order=current_order,
            palette=palette,
            ax=ax,
            edgecolor="0.3",
            linewidth=0.5,
        )
        ax.set_title(f"Global Metrics -- {metric}", fontsize=14, weight="bold", pad=12)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_xlabel("")
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
        ax.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
        _annotate_grouped_metric_bars(ax, current_order, run_id_map)

        handles, labels = ax.get_legend_handles_labels()
        id_labels = [f"{run_id_map[label]:02d}: {label}" for label in labels]
        ax.legend(
            handles, id_labels, title="Run ID",
            bbox_to_anchor=(1.02, 1), loc="upper left",
            borderaxespad=0, framealpha=0.85, fontsize=7
        )
        slug = metric_slug.get(metric, metric.lower().replace("-", "_"))
        _finalize(fig, out_dir / f"01_global_metric_{slug}.png")

    # Merged 2x2 figure.
    fig, axes = plt.subplots(2, 2, figsize=(max(14, 1.2 * len(hue_order)), 10))
    axes_flat = axes.flatten()
    legend_handles = None
    legend_labels = None

    for i, metric in enumerate(GLOBAL_METRICS):
        ax = axes_flat[i]
        sub = melt[melt["Metric"] == metric]
        sns.barplot(
            data=sub,
            x="Metric",
            y="Score",
            hue="Run",
            hue_order=hue_order,
            palette=palette,
            ax=ax,
            edgecolor="0.3",
            linewidth=0.5,
        )
        ax.set_title(metric, fontsize=12, weight="bold", pad=9)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_xlabel("")
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
        ax.grid(True, axis="y", which="major", linestyle="--", alpha=0.4)
        _annotate_grouped_metric_bars(ax, hue_order, run_id_map)
        handles, labels = ax.get_legend_handles_labels()
        if legend_handles is None:
            legend_handles = handles
            legend_labels = labels
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    if legend_handles is not None and legend_labels is not None:
        id_labels = [f"{run_id_map[label]:02d}: {label}" for label in legend_labels]
        fig.legend(
            legend_handles,
            id_labels,
            title="Run ID",
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            framealpha=0.85,
            fontsize=7,
        )
    fig.suptitle("Global Metrics -- 2x2 Grid", fontsize=14, weight="bold", y=1.02)
    _finalize(fig, out_dir / "01_global_metrics_grouped.png")


def plot_global_per_run(df: pd.DataFrame, palette, hue_order, out_dir: Path):
    """Horizontal bar; each run on y-axis, metrics side-by-side."""
    # Sort by Macro-F1 (best first) for cleaner model comparison.
    run_order = (
        df[["Run", "Macro-F1"]]
        .drop_duplicates()
        .sort_values("Macro-F1", ascending=False)["Run"]
        .tolist()
    )
    melt = df.melt(id_vars=["Run"], value_vars=GLOBAL_METRICS,
                   var_name="Metric", value_name="Score")
    fig_h = max(8, 0.45 * len(run_order))
    fig, ax = plt.subplots(figsize=(12, fig_h))
    metric_pal = sns.color_palette("Set2", n_colors=len(GLOBAL_METRICS))
    sns.barplot(data=melt, y="Run", x="Score",
                hue="Metric", palette=metric_pal,
                ax=ax, orient="h", edgecolor="0.3", linewidth=0.5,
                order=run_order)

    # Use compact Run IDs on y-axis for cleaner look, consistent with 01/04 legends.
    run_id_map = {run: idx + 1 for idx, run in enumerate(run_order)}
    ax.set_yticklabels([f"{run_id_map[r]:02d}" for r in run_order], fontsize=8)
    ax.set_title("Global Metrics -- all runs (grouped by run)",
                 fontsize=14, weight="bold", pad=12)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Score")
    ax.set_ylabel("Run ID")
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    ax.grid(True, axis="x", which="major", linestyle="--", alpha=0.4)
    _bar_label(ax, fontsize=7, fmt="%.3f")
    _legend_outside(ax, title="Metric", fontsize=8)

    key_path = out_dir / "02_global_metrics_run_id_key.csv"
    pd.DataFrame(
        [{"ID": run_id_map[r], "Run": r} for r in run_order]
    ).to_csv(key_path, index=False)
    print(f"  Saved -> {key_path.name}")

    _finalize(fig, out_dir / "02_global_metrics_per_run.png")


def plot_recall_by_grade(df_class: pd.DataFrame, palette, hue_order, out_dir: Path):
    """
    Single-panel recall-by-grade comparison with readable run IDs.
    - All runs on one plot for direct comparison.
    - End labels at Grade 3 use ID numbers with collision-aware spacing.
    - Side key panel maps ID -> full run name.
    """
    plot_df = df_class.copy()
    id_map = {run: i + 1 for i, run in enumerate(hue_order)}

    # Save mapping for external use (slides/paper tables).
    key_csv = out_dir / "03_recall_by_grade_key.csv"
    pd.DataFrame(
        [{"ID": idx, "Run": run} for run, idx in id_map.items()]
    ).to_csv(key_csv, index=False)
    print(f"  Saved -> {key_csv.name}")

    fig, (ax, ax_key) = plt.subplots(
        1,
        2,
        figsize=(14.2, max(7.2, 0.19 * len(hue_order) + 4.8)),
        gridspec_kw={"width_ratios": [2.45, 1.3]},
    )

    sns.lineplot(
        data=plot_df,
        x="Grade",
        y="Recall",
        hue="Run",
        hue_order=hue_order,
        palette=palette,
        marker="o",
        linewidth=1.15,
        markersize=4.0,
        alpha=0.72,
        legend=False,
        ax=ax,
    )

    # Global average trend for context.
    avg = plot_df.groupby("Grade", as_index=False)["Recall"].mean()
    ax.plot(
        avg["Grade"],
        avg["Recall"],
        color="black",
        linewidth=2.6,
        marker="D",
        markersize=5,
        zorder=5,
    )

    # End IDs at Grade 3 with spacing so labels remain readable.
    end_df = (
        plot_df[plot_df["Grade"] == 3]
        .copy()
        .sort_values("Recall")
        .reset_index(drop=True)
    )
    y_raw = end_df["Recall"].to_numpy(dtype=float)
    y_min, y_max = 0.0, 1.05
    min_gap = 0.018
    y_adj = y_raw.copy()
    for i in range(1, len(y_adj)):
        y_adj[i] = max(y_adj[i], y_adj[i - 1] + min_gap)
    if len(y_adj) > 0 and y_adj[-1] > y_max:
        y_adj -= (y_adj[-1] - y_max)
    if len(y_adj) > 0 and y_adj[0] < y_min:
        y_adj += (y_min - y_adj[0])
    y_adj = np.clip(y_adj, y_min, y_max)

    for (_, row), y_label in zip(end_df.iterrows(), y_adj):
        run = row["Run"]
        x0, y0 = 3.0, float(row["Recall"])
        x1 = 3.13
        ax.plot([x0, x1 - 0.015], [y0, y_label], color=palette[run], linewidth=0.8, alpha=0.82)
        ax.text(
            x1,
            y_label,
            f"{id_map[run]:02d}",
            ha="left",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color="black",
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "0.6", "alpha": 0.9},
        )

    ax.set_title("Recall (Sensitivity) by Fracture Grade", fontsize=14, weight="bold", pad=10)
    ax.set_ylabel("Recall / Sensitivity")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-0.05, 3.34)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Grade 0\n(Healthy)", "Grade 1", "Grade 2", "Grade 3"])
    ax.grid(True, linestyle="--", alpha=0.35)

    # Side key panel: ID -> full run name.
    ax_key.axis("off")
    ax_key.set_title("Run ID Key", fontsize=12, weight="bold", pad=10)
    lines = [f"{id_map[r]:02d}: {r}" for r in hue_order]
    n_lines = len(lines)
    n_cols = 2 if n_lines > 24 else 1
    per_col = int(math.ceil(n_lines / n_cols))
    for col in range(n_cols):
        start = col * per_col
        end = min((col + 1) * per_col, n_lines)
        chunk = lines[start:end]
        x_pos = 0.02 + col * 0.49
        y_step = 0.94 / max(len(chunk), 1)
        for idx, text in enumerate(chunk):
            y_pos = 0.98 - idx * y_step
            ax_key.text(x_pos, y_pos, text, transform=ax_key.transAxes,
                        ha="left", va="top", fontsize=7.2)

    _finalize(fig, out_dir / "03_recall_by_grade.png")


def plot_binary(df_binary: pd.DataFrame, hue_order, out_dir: Path):
    """Binary metric barplots as 4 separate figures + one merged 2x2 panel."""
    run_order = (
        df_binary[["Run", "Binary F1"]]
        .drop_duplicates()
        .sort_values("Binary F1", ascending=False)["Run"]
        .tolist()
    )
    bin_cols = ["Binary Sensitivity", "Binary Specificity", "Binary F1", "Binary Precision"]
    melt = df_binary.melt(
        id_vars=["Run"],
        value_vars=bin_cols,
        var_name="Metric",
        value_name="Score",
    )
    run_palette = dict(zip(hue_order, sns.color_palette("tab20", n_colors=max(len(hue_order), 1))))
    run_id_map = {run: idx + 1 for idx, run in enumerate(run_order)}
    metric_slug = {
        "Binary Sensitivity": "sensitivity",
        "Binary Specificity": "specificity",
        "Binary F1": "f1",
        "Binary Precision": "precision",
    }

    # 4 separate figures (one per metric), same style.
    for metric in bin_cols:
        sub = melt[melt["Metric"] == metric]
        fig_w = max(10, 0.55 * len(run_order))
        fig, ax = plt.subplots(figsize=(fig_w, 6))
        sns.barplot(
            data=sub,
            x="Metric",
            y="Score",
            hue="Run",
            hue_order=run_order,
            palette=run_palette,
            ax=ax,
            edgecolor="0.3",
            linewidth=0.5,
        )
        ax.set_title(f"Binary Classification Metrics -- {metric}", fontsize=14, weight="bold", pad=12)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_xlabel("")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        _annotate_grouped_metric_bars(ax, run_order, run_id_map)

        handles, labels = ax.get_legend_handles_labels()
        id_labels = [f"{run_id_map[label]:02d}: {label}" for label in labels]
        ax.legend(
            handles, id_labels, title="Run ID",
            bbox_to_anchor=(1.02, 1), loc="upper left",
            borderaxespad=0, framealpha=0.85, fontsize=7
        )
        slug = metric_slug.get(metric, metric.lower().replace(" ", "_"))
        _finalize(fig, out_dir / f"04_binary_metric_{slug}.png")

    # Merged 2x2 figure.
    fig, axes = plt.subplots(2, 2, figsize=(max(14, 1.2 * len(run_order)), 10))
    axes_flat = axes.flatten()
    legend_handles = None
    legend_labels = None

    for i, metric in enumerate(bin_cols):
        ax = axes_flat[i]
        sub = melt[melt["Metric"] == metric]
        sns.barplot(
            data=sub,
            x="Metric",
            y="Score",
            hue="Run",
            hue_order=run_order,
            palette=run_palette,
            ax=ax,
            edgecolor="0.3",
            linewidth=0.5,
        )
        ax.set_title(metric, fontsize=12, weight="bold", pad=9)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_xlabel("")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        _annotate_grouped_metric_bars(ax, run_order, run_id_map)
        handles, labels = ax.get_legend_handles_labels()
        if legend_handles is None:
            legend_handles = handles
            legend_labels = labels
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    if legend_handles is not None and legend_labels is not None:
        id_labels = [f"{run_id_map[label]:02d}: {label}" for label in legend_labels]
        fig.legend(
            legend_handles,
            id_labels,
            title="Run ID",
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            framealpha=0.85,
            fontsize=7,
        )
    fig.suptitle("Binary Classification Metrics -- 2x2 Grid", fontsize=14, weight="bold", y=1.02)
    _finalize(fig, out_dir / "04_binary_metrics.png")


def plot_heatmap(summary: pd.DataFrame, out_dir: Path):
    """Color-coded heatmap of all metrics × all runs (ranked best->worst)."""
    metric_cols = (
        GLOBAL_METRICS +
        ["Binary Precision", "Binary Sensitivity", "Binary F1", "Binary Specificity"] +
        [f"Grade {g} Recall" for g in range(NUM_CLASSES)]
    )
    cols = [c for c in metric_cols if c in summary.columns]
    if not cols:
        return

    df_all = summary[cols].astype(float)
    fig_h = max(6, 0.35 * len(df_all))
    fig, ax = plt.subplots(figsize=(14, fig_h))
    sns.heatmap(df_all,
                annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
                linewidths=0.4, ax=ax, annot_kws={"fontsize": 7})
    ax.set_title("Metric Heatmap -- all runs (ranked best -> worst)", fontsize=14, weight="bold", pad=12)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", labelsize=8, rotation=35)
    _finalize(fig, out_dir / "05_heatmap_summary.png")


def plot_grade_recall_heatmap(df_class: pd.DataFrame, hue_order: list, out_dir: Path):
    """Heatmap focused only on per-grade recall for easier class-level comparison."""
    pivot = (
        df_class.pivot(index="Run", columns="Grade", values="Recall")
        .rename(columns={g: f"Grade {g}" for g in range(NUM_CLASSES)})
        .loc[hue_order]
    )
    fig_h = max(6, 0.33 * len(hue_order))
    fig, ax = plt.subplots(figsize=(7, fig_h))
    sns.heatmap(
        pivot.astype(float),
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        linewidths=0.4,
        ax=ax,
        annot_kws={"fontsize": 8},
    )
    ax.set_title("Recall Heatmap by Grade", fontsize=14, weight="bold", pad=12)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)
    ax.tick_params(axis="x", labelsize=9, rotation=0)
    _finalize(fig, out_dir / "06_grade_recall_heatmap.png")


def plot_class_balance(df_support: pd.DataFrame, hue_order: list, out_dir: Path):
    """Stacked bar chart of class composition to show imbalance in eval sets."""
    pivot = (
        df_support.pivot(index="Run", columns="Grade", values="Proportion")
        .rename(columns={g: f"Grade {g}" for g in range(NUM_CLASSES)})
        .loc[hue_order]
    )
    fig, ax = plt.subplots(figsize=(max(10, 0.6 * len(hue_order)), 5.5))
    colors = sns.color_palette("Set2", n_colors=NUM_CLASSES)
    bottom = np.zeros(len(pivot), dtype=float)
    x = np.arange(len(pivot))

    for idx, col in enumerate(pivot.columns):
        vals = pivot[col].to_numpy(dtype=float)
        ax.bar(x, vals, bottom=bottom, color=colors[idx], label=col, edgecolor="0.3", linewidth=0.5)
        bottom += vals

    ax.set_title("Class Distribution per Run (Imbalance View)", fontsize=14, weight="bold", pad=12)
    ax.set_ylabel("Proportion")
    ax.set_ylim(0, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=45, ha="right", fontsize=8)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    _legend_outside(ax, title="True Class")
    _finalize(fig, out_dir / "07_class_balance_stacked.png")


def plot_majority_minority_tradeoff(
    df_class: pd.DataFrame,
    out_dir: Path,
    mm_cfg: dict,
    run_palette: dict,
):
    """
    Scatter: Grade-0 recall vs mean recall on minority fracture grades (1-3).
    Uses numeric point IDs plus a side key to avoid label overlap.
    """
    pivot = df_class.pivot(index="Run", columns="Grade", values="Recall")
    needed = [0, 1, 2, 3]
    if any(g not in pivot.columns for g in needed):
        return

    trade = pd.DataFrame({
        "Run": pivot.index,
        "Grade0Recall": pivot[0].astype(float),
        "FractureMeanRecall": pivot[[1, 2, 3]].mean(axis=1).astype(float),
    }).sort_values(["FractureMeanRecall", "Grade0Recall"], ascending=False).reset_index(drop=True)
    trade["BaseModel"] = trade["Run"].map(_base_model_from_run_label)
    trade["StageTag"] = trade["Run"].map(_stage_from_run_label)

    # Assign one stable numeric ID per base model so s1/s2 share the same ID.
    unique_bases = sorted(trade["BaseModel"].unique().tolist())
    base_to_id = {name: idx + 1 for idx, name in enumerate(unique_bases)}
    trade["ID"] = trade["BaseModel"].map(base_to_id).astype(int)
    base_palette = dict(zip(unique_bases, sns.color_palette("tab20", n_colors=max(len(unique_bases), 1))))

    label_mode = mm_cfg.get("label_mode", "all")
    topk = int(mm_cfg.get("topk", 12))
    point_encoding = mm_cfg.get("point_encoding", "color-shape")
    axis_mode = mm_cfg.get("axis_mode", "auto")
    topk = max(1, topk)

    # Save lookup tables for slides/papers.
    key_path = out_dir / "08_majority_minority_label_key.csv"
    trade[["ID", "BaseModel", "StageTag", "Run", "Grade0Recall", "FractureMeanRecall"]].to_csv(key_path, index=False)
    print(f"  Saved -> {key_path.name}")

    base_key_path = out_dir / "08_majority_minority_base_key.csv"
    pd.DataFrame(
        {"ID": [base_to_id[name] for name in unique_bases], "BaseModel": unique_bases}
    ).to_csv(base_key_path, index=False)
    print(f"  Saved -> {base_key_path.name}")

    show_side_key = label_mode in {"all", "topk"}
    if show_side_key:
        fig, (ax, ax_key) = plt.subplots(
            1,
            2,
            figsize=(12.8, 7.0),
            gridspec_kw={"width_ratios": [2.0, 1.35]},
        )
    else:
        fig, ax = plt.subplots(figsize=(8.0, 6.5))
        ax_key = None

    stage_levels = sorted(trade["StageTag"].dropna().unique().tolist())
    marker_cycle = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "h", "*"]
    markers = {stage: marker_cycle[i % len(marker_cycle)] for i, stage in enumerate(stage_levels)}

    scatter_kwargs = {
        "data": trade,
        "x": "Grade0Recall",
        "y": "FractureMeanRecall",
        "s": 128,
        "ax": ax,
        "edgecolor": "black",
        "linewidth": 0.6,
    }
    if point_encoding == "uniform":
        scatter_kwargs["color"] = "#1f77b4"
    elif point_encoding == "color":
        scatter_kwargs["hue"] = "BaseModel"
        scatter_kwargs["palette"] = base_palette
        scatter_kwargs["legend"] = False
    elif point_encoding == "shape":
        scatter_kwargs["style"] = "StageTag"
        scatter_kwargs["markers"] = markers
        scatter_kwargs["color"] = "#1f77b4"
    else:  # color-shape
        # Color by base model (matches ID key), shape by stage (s1/s2).
        scatter_kwargs["hue"] = "BaseModel"
        scatter_kwargs["palette"] = base_palette
        scatter_kwargs["style"] = "StageTag"
        scatter_kwargs["markers"] = markers
        scatter_kwargs["legend"] = False
    sns.scatterplot(**scatter_kwargs)

    if point_encoding in {"shape", "color-shape"}:
        stage_handles = []
        for stage in stage_levels:
            stage_handles.append(
                Line2D(
                    [0], [0], marker=markers[stage], linestyle="",
                    markerfacecolor="#7f7f7f", markeredgecolor="black",
                    markersize=7, label=stage.upper()
                )
            )
        ax.legend(handles=stage_handles, title="Stage", loc="lower right", framealpha=0.85, fontsize=8)

    # Label policy:
    # - Default: print ID inside marker (cleanest, no tag).
    # - If points overlap, use external label + leader line only for those overlaps.
    texts = []
    anchors = []
    label_df = trade
    if label_mode == "topk":
        label_df = trade.nlargest(topk, "FractureMeanRecall").sort_values("ID")
    elif label_mode == "none":
        label_df = trade.iloc[0:0]

    # Detect overlaps in display space among points that are intended to be labeled.
    # Use overlap ratio; only switch to external tags when overlap > 40%.
    point_df = label_df[["Grade0Recall", "FractureMeanRecall", "ID"]].copy()
    overlap_ids = set()
    if len(point_df) > 1:
        xy_disp = np.array([
            ax.transData.transform((float(r.Grade0Recall), float(r.FractureMeanRecall)))
            for r in point_df.itertuples(index=False)
        ])

        # Convert scatter area (points^2) to an approximate marker radius in pixels.
        marker_area_points2 = float(scatter_kwargs.get("s", 128))
        marker_radius_points = np.sqrt(marker_area_points2 / np.pi)
        marker_radius_px = marker_radius_points * fig.dpi / 72.0

        def circle_overlap_ratio(dist_px: float, radius_px: float) -> float:
            # Ratio is intersection area / area of one marker circle.
            if dist_px >= 2.0 * radius_px:
                return 0.0
            if dist_px <= 0.0:
                return 1.0
            r = radius_px
            d = dist_px
            alpha = 2.0 * np.arccos(np.clip(d / (2.0 * r), -1.0, 1.0))
            inter = r * r * (alpha - np.sin(alpha))
            circle_area = np.pi * r * r
            return float(inter / max(circle_area, 1e-9))

        overlap_ratio_threshold = 0.40
        for i in range(len(xy_disp)):
            for j in range(i + 1, len(xy_disp)):
                d = np.linalg.norm(xy_disp[i] - xy_disp[j])
                overlap_ratio = circle_overlap_ratio(d, marker_radius_px)
                if overlap_ratio > overlap_ratio_threshold:
                    overlap_ids.add(int(point_df.iloc[i]["ID"]))
                    overlap_ids.add(int(point_df.iloc[j]["ID"]))

    for _, row in label_df.iterrows():
        x = float(row["Grade0Recall"])
        y = float(row["FractureMeanRecall"])
        pid = int(row["ID"])

        # Non-overlapping points: place ID inside marker.
        if pid not in overlap_ids:
            ax.text(
                x,
                y,
                f"{pid:02d}",
                ha="center",
                va="center",
                fontsize=6.7,
                fontweight="bold",
                color="white",
                zorder=5,
            )
            continue

        # Stage-specific initial offsets reduce immediate collisions for s1/s2 points.
        stage_tag = str(row["StageTag"]).lower()
        if stage_tag == "s1":
            dx, dy = -0.010, 0.009
        elif stage_tag == "s2":
            dx, dy = 0.010, -0.009
        else:
            dx, dy = 0.009, 0.009

        t = ax.text(
            x + dx,
            y + dy,
            f"{pid:02d}",
            fontsize=7.5,
            fontweight="bold",
            alpha=0.82,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "0.6", "alpha": 0.62},
            zorder=4,
        )
        texts.append(t)
        anchors.append((x, y))

    if texts:
        _simple_repel_texts(ax, texts, anchors, max_iter=220)
        _nudge_labels_from_edges(ax, texts, anchors)
        _enforce_min_anchor_distance(ax, texts, anchors, min_px=14.0)

        # Leader lines from each point to its label with a small gap at both ends.
        fig.canvas.draw()
        for text, (xa, ya) in zip(texts, anchors):
            xt, yt = text.get_position()

            p0 = np.array(ax.transData.transform((xa, ya)), dtype=float)
            p1 = np.array(ax.transData.transform((xt, yt)), dtype=float)
            v = p1 - p0
            d = np.linalg.norm(v)
            if d < 1e-6:
                continue
            u = v / d

            # Keep line slightly away from node center and label center.
            p0s = p0 + u * 8.0
            p1s = p1 - u * 5.0
            x0s, y0s = ax.transData.inverted().transform(p0s)
            x1s, y1s = ax.transData.inverted().transform(p1s)
            ax.plot([x0s, x1s], [y0s, y1s], color="0.58", linewidth=0.7, alpha=0.75, zorder=2)

    ax.set_title("Majority vs Minority Recall Trade-off", fontsize=14, weight="bold", pad=12)
    ax.set_xlabel("Grade 0 Recall (majority class)")
    ax.set_ylabel("Mean Recall of Grades 1-3 (minority classes)")

    # Axis mode can zoom into the occupied region for better visual separation.
    x_vals = trade["Grade0Recall"].to_numpy(dtype=float)
    y_vals = trade["FractureMeanRecall"].to_numpy(dtype=float)
    if axis_mode == "fixed":
        x_min, x_max = 0.0, 1.03
        y_min, y_max = 0.0, 1.03
    else:
        x_pad = 0.05 if axis_mode == "auto" else 0.025
        y_pad = 0.05 if axis_mode == "auto" else 0.025
        x_min = max(0.0, float(np.min(x_vals)) - x_pad)
        x_max = min(1.03, float(np.max(x_vals)) + x_pad)
        y_min = max(0.0, float(np.min(y_vals)) - y_pad)
        y_max = min(1.03, float(np.max(y_vals)) + y_pad)

        # Guarantee non-degenerate ranges.
        if (x_max - x_min) < 0.2:
            cx = 0.5 * (x_min + x_max)
            x_min = max(0.0, cx - 0.1)
            x_max = min(1.03, cx + 0.1)
        if (y_max - y_min) < 0.2:
            cy = 0.5 * (y_min + y_max)
            y_min = max(0.0, cy - 0.1)
            y_max = min(1.03, cy + 0.1)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Side key panel: ID -> run label for slide-friendly lookup.
    if show_side_key and ax_key is not None:
        ax_key.axis("off")
        title_suffix = "(Top-K)" if label_mode == "topk" else ""
        ax_key.set_title(f"Point ID Key {title_suffix}".strip(), fontsize=12, weight="bold", pad=10)

        if label_mode == "topk":
            visible_ids = sorted(label_df["ID"].unique().tolist())
            entries = [(i, name) for name, i in base_to_id.items() if i in visible_ids]
        else:
            entries = [(i, name) for name, i in base_to_id.items()]
        n_lines = len(entries)
        n_cols = 2 if n_lines > 22 else 1
        per_col = int(math.ceil(n_lines / n_cols))

        for col in range(n_cols):
            start = col * per_col
            end = min((col + 1) * per_col, n_lines)
            chunk = entries[start:end]
            x_pos = 0.02 + col * 0.49
            y_step = 0.94 / max(len(chunk), 1)
            for idx, (entry_id, entry_name) in enumerate(chunk):
                y_pos = 0.98 - idx * y_step
                base_color = base_palette.get(entry_name, "#666666")
                ax_key.text(
                    x_pos,
                    y_pos,
                    f"{entry_id:02d}",
                    transform=ax_key.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.2,
                    fontweight="bold",
                    color="black",
                    bbox={"boxstyle": "round,pad=0.12", "fc": base_color, "ec": "none", "alpha": 0.48},
                )
                ax_key.text(
                    x_pos + 0.095,
                    y_pos,
                    f": {entry_name}",
                    transform=ax_key.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7.2,
                )

    _finalize(fig, out_dir / "08_majority_minority_tradeoff.png")


# ── Ranked bar plots ──────────────────────────────────────────

def plot_ranked_macro_f1(df_global: pd.DataFrame, out_dir: Path):
    _ranked_bar(
        df_global.set_index("Run")["Macro-F1"],
        title="Macro-F1 -- ranked best -> worst",
        ylabel="Macro-F1",
        path=out_dir / "09_ranked_macro_f1.png",
    )


def plot_ranked_macro_recall(df_global: pd.DataFrame, out_dir: Path):
    _ranked_bar(
        df_global.set_index("Run")["Macro-R"],
        title="Macro Recall (Macro-R) -- ranked best -> worst",
        ylabel="Macro Recall",
        path=out_dir / "10_ranked_macro_recall.png",
        cmap_name="YlOrRd",
    )


def plot_ranked_binary_sensitivity(df_binary: pd.DataFrame, out_dir: Path):
    _ranked_bar(
        df_binary.set_index("Run")["Binary Sensitivity"],
        title="Binary Sensitivity (Fracture Detection Recall) -- ranked best -> worst",
        ylabel="Binary Sensitivity",
        path=out_dir / "11_ranked_binary_sensitivity.png",
        cmap_name="PuRd",
    )


def plot_ranked_grade_recall(df_class: pd.DataFrame, grade: int,
                              out_dir: Path, file_idx: int):
    grade_df = df_class[df_class["Grade"] == grade].set_index("Run")["Recall"]
    _ranked_bar(
        grade_df,
        title=f"Grade {grade} Recall -- ranked best -> worst",
        ylabel=f"Grade {grade} Recall",
        path=out_dir / f"{file_idx:02d}_ranked_grade{grade}_recall.png",
        cmap_name="Blues_r",
    )


def save_figure_manifest(figures: list[tuple[str, str]], out_dir: Path) -> None:
    """Save a paper-friendly figure caption template CSV."""
    df = pd.DataFrame(figures, columns=["Figure File", "Suggested Caption"])
    manifest_path = out_dir / "paper_figure_manifest.csv"
    df.to_csv(manifest_path, index=False)
    print(f"  Saved -> {manifest_path.name}")


# ──────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ──────────────────────────────────────────────────────────────

def run_plots(entries: list[dict], out_dir: Path, mm_cfg: dict, sort_01: bool = False) -> None:
    print(f"\nBuilding dataframes from {sum(e.get('enabled', True) for e in entries)} enabled entries...\n")
    df_global, df_class, df_binary, df_support, hue_order = build_dataframes(entries)

    if df_global.empty:
        print("\nNo valid SVM result files could be parsed. Exiting.")
        return

    n_runs = len(hue_order)
    palette_colors = sns.color_palette("tab20", n_colors=max(n_runs, 1))
    palette = dict(zip(hue_order, palette_colors))

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating {n_runs}-entry plots -> {out_dir}\n")

    summary = build_summary_table(df_global, df_binary, df_class)
    save_figure5_data(summary, out_dir)

    plot_global_grouped(df_global, palette, hue_order, out_dir, sort_01=sort_01)
    plot_global_per_run(df_global, palette, hue_order, out_dir)
    plot_recall_by_grade(df_class,  palette, hue_order, out_dir)
    plot_binary(df_binary, hue_order, out_dir)
    plot_heatmap(summary, out_dir)
    plot_grade_recall_heatmap(df_class, hue_order, out_dir)
    plot_class_balance(df_support, hue_order, out_dir)
    plot_majority_minority_tradeoff(df_class, out_dir, mm_cfg, palette)

    # Ranked bar plots
    plot_ranked_macro_f1(df_global, out_dir)
    plot_ranked_macro_recall(df_global, out_dir)
    plot_ranked_binary_sensitivity(df_binary, out_dir)
    plot_ranked_grade_recall(df_class, grade=0, out_dir=out_dir, file_idx=12)
    plot_ranked_grade_recall(df_class, grade=1, out_dir=out_dir, file_idx=13)
    plot_ranked_grade_recall(df_class, grade=2, out_dir=out_dir, file_idx=14)
    plot_ranked_grade_recall(df_class, grade=3, out_dir=out_dir, file_idx=15)

    # Summary CSV (sorted by best multiclass models)
    summary = summary.round(4)
    csv_path = out_dir / "summary_table.csv"
    summary.to_csv(csv_path)
    print(f"\n  Saved -> {csv_path.name}")
    print("\n── Summary ──────────────────────────────────────────────────")
    print(summary.to_string())
    print(f"\nAll outputs written to: {out_dir}")


def run_paper_pack(entries: list[dict], out_dir: Path, mm_cfg: dict) -> None:
    """Generate a curated subset of publication-ready figures."""
    print(f"\nBuilding dataframes from {sum(e.get('enabled', True) for e in entries)} enabled entries...\n")
    df_global, df_class, df_binary, df_support, hue_order = build_dataframes(entries)

    if df_global.empty:
        print("\nNo valid SVM result files could be parsed. Exiting.")
        return

    n_runs = len(hue_order)
    palette_colors = sns.color_palette("tab20", n_colors=max(n_runs, 1))
    palette = dict(zip(hue_order, palette_colors))

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nGenerating paper-pack figures for {n_runs} entries -> {out_dir}\n")
    summary = build_summary_table(df_global, df_binary, df_class)
    save_figure5_data(summary, out_dir)

    # Curated subset for paper readability and class-imbalance reporting.
    plot_global_per_run(df_global, palette, hue_order, out_dir)
    plot_heatmap(summary, out_dir)
    plot_grade_recall_heatmap(df_class, hue_order, out_dir)
    plot_class_balance(df_support, hue_order, out_dir)
    plot_majority_minority_tradeoff(df_class, out_dir, mm_cfg, palette)
    plot_ranked_macro_f1(df_global, out_dir)
    plot_ranked_binary_sensitivity(df_binary, out_dir)
    plot_ranked_grade_recall(df_class, grade=1, out_dir=out_dir, file_idx=13)
    plot_ranked_grade_recall(df_class, grade=2, out_dir=out_dir, file_idx=14)
    plot_ranked_grade_recall(df_class, grade=3, out_dir=out_dir, file_idx=15)

    figure_manifest = [
        ("02_global_metrics_per_run", "Global metrics (Accuracy, Macro-P, Macro-R, Macro-F1) grouped by run."),
        ("05_heatmap_summary", "Metric heatmap across runs, sorted by best multiclass models."),
        ("06_grade_recall_heatmap", "Per-grade recall heatmap across all runs."),
        ("07_class_balance_stacked", "Class-distribution proportions per run (imbalance view)."),
        ("08_majority_minority_tradeoff", "Trade-off between majority-class recall and minority-class recall."),
        ("09_ranked_macro_f1", "Runs ranked by Macro-F1."),
        ("11_ranked_binary_sensitivity", "Runs ranked by binary sensitivity for fractured detection."),
        ("13_ranked_grade1_recall", "Runs ranked by Grade-1 recall."),
        ("14_ranked_grade2_recall", "Runs ranked by Grade-2 recall."),
        ("15_ranked_grade3_recall", "Runs ranked by Grade-3 recall."),
    ]
    save_figure_manifest(figure_manifest, out_dir)

    # Summary CSV remains useful for table generation and supplementary materials.
    summary = summary.round(4)
    csv_path = out_dir / "summary_table.csv"
    summary.to_csv(csv_path)
    print(f"\n  Saved -> {csv_path.name}")
    print(f"\nPaper-pack outputs written to: {out_dir}")


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    global OUTPUT_FORMATS

    base_dir = Path(args.base) if args.base else DEFAULT_BASE_DIR
    stage_globs = parse_csv_globs(args.stage_dir_globs)
    run_glob = args.run_dir_glob
    try:
        OUTPUT_FORMATS = parse_output_formats(args.save_formats, add_pdf=args.save_pdf)
    except ValueError as e:
        sys.exit(str(e))
    if args.mm_topk < 1:
        sys.exit("--mm-topk must be >= 1")
    setup_plot_theme()
    mm_cfg = {
        "label_mode": args.mm_label_mode,
        "topk": args.mm_topk,
        "point_encoding": args.mm_point_encoding,
        "axis_mode": args.mm_axis_mode,
    }

    # ── Mode: recreate Figure 5 directly from saved data ─────
    if args.figure5_from_data:
        data_path = Path(args.figure5_from_data)
        if not data_path.exists():
            sys.exit(f"Figure 5 data file not found: {data_path}")

        if args.outdir:
            out_dir = Path(args.outdir)
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = base_dir / f"svm_plots_{ts}"
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            summary = load_figure5_data(data_path)
        except Exception as e:
            sys.exit(f"Failed to load --figure5-from-data: {e}")

        save_figure5_data(summary, out_dir)
        plot_heatmap(summary, out_dir)
        print(f"\nFigure 5 recreated from data: {data_path}")
        print(f"Outputs written to: {out_dir}")
        return

    # ── Mode: read from existing config ───────────────────────
    if args.from_config:
        cfg_path = Path(args.from_config)
        if not cfg_path.exists():
            sys.exit(f"Config file not found: {cfg_path}")
        entries, base_dir = load_config(cfg_path)
        print(f"\nUsing config: {cfg_path}  ({len(entries)} entries, "
              f"{sum(e.get('enabled', True) for e in entries)} enabled)\n")
    else:
        # ── Scan ──────────────────────────────────────────────
        print(f"\nScanning: {base_dir}\n")
        print(f"Run folder glob:   {run_glob}")
        print(f"Stage folder globs: {', '.join(stage_globs)}\n")
        entries = scan_entries(base_dir, run_glob=run_glob, stage_globs=stage_globs)
        if not entries:
            sys.exit("No matching result files found for the selected scan patterns.")

        # Determine where to save the config
        cfg_path = Path(args.save_config) if args.save_config \
                   else base_dir / DEFAULT_CONFIG_NAME
        save_config(
            entries,
            base_dir,
            cfg_path,
            run_glob=run_glob,
            stage_globs=stage_globs,
        )

        if args.scan_only:
            print("--scan-only: done. Edit the config and re-run with --from-config.")
            return

    # ── Determine output directory ─────────────────────────────
    if args.outdir:
        out_dir = Path(args.outdir)
    else:
        ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = base_dir / f"svm_plots_{ts}"

    if args.paper_pack:
        run_paper_pack(entries, out_dir, mm_cfg)
    else:
        run_plots(entries, out_dir, mm_cfg, sort_01=args.sort_01)


if __name__ == "__main__":
    main()
