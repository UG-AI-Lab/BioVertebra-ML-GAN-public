"""Plot the released epoch-level GAN training trace."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


def plot_history(history, output):
    data = np.genfromtxt(history, delimiter=",", names=True)
    epochs = data["epoch"]
    if not np.array_equal(epochs, np.arange(1, 2201)):
        raise ValueError("Expected the complete 2,200-epoch history")
    if not all(np.isfinite(data[name]).all() for name in data.dtype.names):
        raise ValueError("History contains missing or nonfinite values")

    def trend(values, width=25):
        enlarged = np.r_[0.0, np.cumsum(values)]
        stop = np.arange(1, len(values) + 1)
        start = np.maximum(0, stop - width)
        return (enlarged[stop] - enlarged[start]) / (stop - start)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), sharex=True, layout="constrained")
    for ax, title in zip(axes, ("CT reconstruction", "Mask reconstruction", "Learning rate")):
        ax.set_title(title, loc="left", fontsize=11, fontweight="semibold", color="#182934")
        ax.set(xlabel="Epoch", xlim=(0, 2250), xticks=[0, 600, 1200, 1800, 2200])
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bcc7cc")
        ax.tick_params(colors="#364955", labelsize=8, length=0, pad=4)
        ax.xaxis.label.set_color("#364955")
        ax.yaxis.label.set_color("#364955")
        ax.grid(axis="y", color="#e6ebee", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axvline(1200, linestyle=(0, (3, 3)), color="#8696a0", linewidth=0.9)

    def loss_curve(ax, values, color, label=None):
        ax.plot(epochs, values, color=color, alpha=0.18, linewidth=0.7)
        ax.plot(epochs, trend(values), color=color, linewidth=1.6, label=label)
        ax.set_ylim(bottom=0)

    loss_curve(axes[0], data["weighted_ct_l1"], "#176d8c")
    axes[0].set_ylabel("Weighted CT L1 loss")
    loss_curve(axes[1], data["weighted_coarse_dice_loss"] / 10, "#ad5c18", "Coarse")
    loss_curve(axes[1], data["weighted_refined_dice_loss"] / 15, "#176d8c", "Refined")
    axes[1].set_ylabel("Soft-Dice loss")
    axes[1].legend(frameon=False, fontsize=8)
    axes[2].plot(epochs, data["learning_rate"], color="#554b82", linewidth=1.8)
    axes[2].set_ylim(0, 0.000223)
    axes[2].set_yticks([0, 0.00005, 0.0001, 0.00015, 0.0002])
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 0.0001:g}"))
    axes[2].set_ylabel("Learning rate (×10⁻⁴)")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot_history(args.history, args.output)
