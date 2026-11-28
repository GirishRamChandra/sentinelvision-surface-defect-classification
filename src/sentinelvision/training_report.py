"""Compare completed Task 03 runs using internal validation metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from .eda import export
from .networks import ARCHITECTURES

LABELS = ("Custom CNN", "ResNet-18", "EfficientNet-B0")
COLORS = ("#0072B2", "#D55E00", "#009E73")


def report(root: Path) -> dict:
    summaries = [json.loads((root / name / "summary.json").read_text()) for name in ARCHITECTURES]
    histories = [pd.read_csv(root / name / "history.csv") for name in ARCHITECTURES]
    if len({item["manifest_sha256"] for item in summaries}) != 1:
        raise ValueError("Runs used different split manifests.")
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    for measure in ("loss", "accuracy", "macro_f1"):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout="constrained")
        for ax, rows, summary, label, color in zip(axes, histories, summaries, LABELS, COLORS, strict=True):
            if measure != "macro_f1":
                ax.plot(rows.epoch, rows[f"train_{measure}"], "--", color=color, label="Training")
            ax.plot(rows.epoch, rows[f"val_{measure}"], color=color, label="Internal validation")
            ax.axvline(summary["best"]["epoch"], color="#666666", linestyle=":", label="Selected epoch")
            ax.set(title=label, xlabel="Epoch")
            ax.grid(alpha=0.2)
        ylabel = {"loss": "Cross-entropy loss", "accuracy": "Accuracy", "macro_f1": "Macro F1"}[measure]
        axes[0].set_ylabel(ylabel)
        axes[-1].legend(frameon=False, fontsize=8)
        if measure != "loss":
            axes[0].yaxis.set_major_formatter(PercentFormatter(1))
        export(fig, figures, measure)

    metric_keys = ("val_accuracy", "val_macro_precision", "val_macro_recall", "val_macro_f1")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    for ax, key in zip(axes.flat, metric_keys, strict=True):
        bars = ax.bar(LABELS, [run["best"][key] for run in summaries], color=COLORS)
        ax.bar_label(bars, labels=[f"{bar.get_height():.1%}" for bar in bars], padding=3)
        ax.set(title=key.removeprefix("val_").replace("_", " ").capitalize(), ylim=(0, 1.12))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Internal validation at each model’s selected epoch")
    export(fig, figures, "validation_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, key, scale, label in zip(axes, ("training_seconds", "parameters"), (60, 1e6),
                                     ("Measured epoch time (minutes)", "Parameters (millions)"), strict=True):
        bars = ax.barh(LABELS, [run[key] / scale for run in summaries], color=COLORS)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.margins(x=0.2)
        ax.set_xlabel(label)
        ax.invert_yaxis()
    export(fig, figures, "training_cost")

    winner = max(summaries, key=lambda item: item["best"]["val_macro_f1"])
    selection = {
        "architecture": winner["architecture"], "best": winner["best"],
        "rule": "Highest internal validation macro F1; exact ties use cnn, resnet18, efficientnet_b0 order.",
    }
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    pd.DataFrame([
        {**{key: run[key] for key in (
            "architecture", "parameters", "trainable_warmup", "trainable_finetune", "epochs",
            "training_seconds", "peak_allocated_bytes", "peak_reserved_bytes",
        )}, "best_epoch": run["best"]["epoch"], **{key: run["best"][key] for key in metric_keys}}
        for run in summaries
    ]).to_csv(root / "comparison.csv", index=False)
    return selection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/task03"))
    print(json.dumps(report(parser.parse_args().output), indent=2))
