from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .style import set_paper_style


def plot_feature_by_grade(df: pd.DataFrame, feature: str, out_path: str | Path, title: str | None = None) -> None:
    import matplotlib.pyplot as plt

    set_paper_style()
    data = [df.loc[df["true_grade"] == grade, feature].dropna().to_numpy() for grade in sorted(df["true_grade"].dropna().unique())]
    labels = [str(int(grade)) for grade in sorted(df["true_grade"].dropna().unique())]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_xlabel("Genant grade")
    ax.set_ylabel(feature)
    ax.set_title(title or feature)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: str | Path, labels: list[int] | None = None) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    set_paper_style()
    labels = labels or [0, 1, 2, 3]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ConfusionMatrixDisplay(matrix, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("True grade")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
