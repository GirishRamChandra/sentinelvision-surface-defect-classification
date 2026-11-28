"""Export held-out evaluation figures from saved measurements."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image

from .eda import export, LABELS as CLASSES, COLORS as CLASS_COLORS
from .training_report import LABELS as MODELS, COLORS as MODEL_COLORS

SHORT = ("Cr", "In", "Pa", "PS", "RS", "Sc")


def percent(axis):
    axis.set_major_formatter(PercentFormatter(1))


def plot_report(root: Path) -> None:
    comparison = pd.read_csv(root / "comparison.csv")
    names = comparison.architecture.tolist()
    tables = [pd.read_csv(root / name / "per_class.csv") for name in names]
    selected = pd.read_csv(root / "resnet18/predictions.csv")
    output = root / "figures"
    output.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, name, title in zip(axes, names, MODELS, strict=True):
        counts = pd.read_csv(root / name / "confusion.csv", index_col=0).to_numpy()
        mesh = ax.imshow(counts, cmap="Blues", vmin=0, vmax=counts.sum(axis=1).max())
        for (row, col), count in np.ndenumerate(counts):
            ax.text(col, row, str(count), ha="center", va="center",
                    color="white" if count >= 35 else "black", fontsize=9)
        ax.set(title=title, xticks=range(6), xticklabels=SHORT, yticks=range(6), yticklabels=SHORT,
               xlabel="Predicted class")
    axes[0].set_ylabel("Actual class")
    fig.colorbar(mesh, ax=axes, label="Images", shrink=0.8)
    fig.supxlabel(" · ".join(f"{short} = {label}" for short, label in zip(SHORT, CLASSES, strict=True)),
                  fontsize=9)
    export(fig, output, "confusion_matrices")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, metric in zip(axes, ("precision", "recall", "f1"), strict=True):
        for i, (table, label, color) in enumerate(zip(tables, MODELS, MODEL_COLORS, strict=True)):
            ax.scatter(table[metric], np.arange(6) + (i - 1) * 0.23, s=30, color=color, label=label)
        ax.set(title=metric.capitalize(), yticks=range(6), yticklabels=CLASSES,
               xlim=(max(0, min(table[metric].min() for table in tables) - 0.03), 1.012))
        percent(ax.xaxis)
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False, fontsize=8)
    export(fig, output, "per_class_performance")

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_macro_ovr")
    labels = ("Accuracy", "Macro precision", "Macro recall", "Macro F1", "Weighted F1", "Macro OvR AUC")
    for i, (row, title, color) in enumerate(zip(comparison.itertuples(), MODELS, MODEL_COLORS, strict=True)):
        ax.scatter([getattr(row, key) for key in keys], np.arange(len(keys)) + (i - 1) * 0.23,
                   label=title, color=color, s=35)
    minimum = comparison[list(keys)].min().min()
    ax.set(yticks=range(len(keys)), yticklabels=labels, xlim=(max(0, minimum - 0.025), 1.012),
           title="Clean held-out performance")
    ax.invert_yaxis()
    percent(ax.xaxis)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=False, loc="lower left")
    export(fig, output, "held_out_comparison")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True, layout="constrained")
    for ax, name, table, title in zip(axes, names, tables, MODELS, strict=True):
        rows = pd.read_csv(root / name / "roc.csv")
        ax.plot([0, 1], [0, 1], "--", color="0.6", linewidth=1)
        for item, label, color in zip(table.itertuples(), CLASSES, CLASS_COLORS, strict=True):
            curve = rows[rows.label.eq(item.label)]
            ax.step(curve.fpr, curve.tpr, where="post", color=color, label=f"{label} ({item.auc_ovr:.3f})")
        ax.set(title=title, xlabel="False positive rate", xlim=(-0.015, 1.015), ylim=(-0.015, 1.03))
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    axes[0].set_ylabel("True positive rate")
    export(fig, output, "roc_ovr")

    bins = pd.read_csv(root / "reliability.csv").dropna(subset=["accuracy"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="0.5", label="Perfect calibration")
    ax.scatter(bins.confidence, bins.accuracy, s=22 + 6 * np.sqrt(bins["count"]), color=MODEL_COLORS[0],
               label="Nonempty bins (size reflects count)")
    ax.set(xlabel="Mean top-label confidence", ylabel="Empirical accuracy",
           title="ResNet-18 reliability on held-out images", xlim=(0, 1.05), ylim=(0, 1.05))
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    percent(ax.xaxis)
    percent(ax.yaxis)
    export(fig, output, "reliability")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True, layout="constrained")
    for ax, correct, label, color in zip(axes, (True, False), ("Correct", "Incorrect"), MODEL_COLORS, strict=False):
        scores = selected.loc[selected.correct.eq(correct), "confidence"]
        ax.hist(scores, bins=np.linspace(0, 1, 31), color=color)
        ax.set(title=f"{label} predictions (n = {len(scores)})", xlabel="Top-label confidence", ylabel="Images")
        if scores.empty:
            ax.text(0.5, 0.5, "No observations", transform=ax.transAxes, ha="center")
        else:
            ax.set_ylim(0, None)
        percent(ax.xaxis)
    export(fig, output, "confidence_distribution")

    coverage = pd.read_csv(root / "coverage.csv")
    fig, ax = plt.subplots(figsize=(6, 4.3), layout="constrained")
    ax.step(coverage.coverage, coverage.accuracy, where="post", color=MODEL_COLORS[0], label="Retained accuracy")
    ax.step(coverage.coverage, coverage.threshold, where="post", color=MODEL_COLORS[1], label="Confidence cutoff")
    ax.set(xlabel="Coverage (fraction retained)", ylabel="Accuracy or cutoff",
           title="ResNet-18 confidence versus coverage", xlim=(0, 1.02),
           ylim=(max(0, min(coverage.accuracy.min(), coverage.threshold.min()) - 0.06), 1.025))
    percent(ax.xaxis)
    percent(ax.yaxis)
    ax.legend(frameon=False)
    export(fig, output, "confidence_coverage")

    examples = pd.read_csv(root / "explanations/examples.csv")
    for page, start in enumerate(range(0, len(examples), 9), start=1):
        chunk = examples.iloc[start:start + 9]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(7.2, 1.75 * len(chunk) + 0.4),
                                 squeeze=False, layout="constrained")
        for row, row_axes in zip(chunk.itertuples(), axes, strict=True):
            for ax, variant in zip(row_axes, ("original", "heatmap", "overlay"), strict=True):
                with Image.open(root / "explanations" / f"{row.stem}_{variant}.png") as image:
                    ax.imshow(image, **({"cmap": "magma", "vmin": 0, "vmax": 255} if variant == "heatmap" else {}))
                ax.axis("off")
            row_axes[0].set_title(f"{row.actual.replace('_', ' ')} · {row.stem.split('_')[-1]}", fontsize=8)
            row_axes[-1].set_title(f"{row.predicted.replace('_', ' ')} · {row.confidence:.2%}", fontsize=8)
        fig.suptitle("Grad-CAM · original (actual), heatmap, overlay (predicted)")
        export(fig, output, f"gradcam_examples_{page}")

    sweep = pd.read_csv(root / "robustness.csv")
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharey=True, layout="constrained")
    for ax, (kind, rows) in zip(axes.flat, sweep.groupby("perturbation", sort=False)):
        levels = [0, *rows.level]
        ax.plot(levels, [0, *rows.accuracy_drop], marker="o", label="Accuracy", color=MODEL_COLORS[0])
        ax.plot(levels, [0, *rows.macro_f1_drop], marker="s", linestyle="--", label="Macro F1", color=MODEL_COLORS[1])
        ax.set(title=kind.capitalize(), xticks=levels, xticklabels=["Clean", *[f"{v:g}" for v in rows.severity]])
        ax.grid(axis="y", alpha=0.2)
        percent(ax.yaxis)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.supylabel("Drop from clean baseline (percentage points)")
    fig.supxlabel("Perturbation setting")
    export(fig, output, "robustness")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for ax, values, label in zip(axes, (comparison.latency_median_ms, comparison.checkpoint_bytes / 2**20),
                                 ("Median batch-one forward latency (ms)", "Best checkpoint size (MiB)"), strict=True):
        bars = ax.barh(MODELS, values, color=MODEL_COLORS)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.margins(x=0.24)
        ax.invert_yaxis()
        ax.set_xlabel(label)
    export(fig, output, "inference_cost")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/task04"))
    plot_report(parser.parse_args().output)
