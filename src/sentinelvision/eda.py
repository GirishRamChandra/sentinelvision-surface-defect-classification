"""Export NEU image grids, quality figures and numerical summaries."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image

from .validate import CLASSES, SEED

LABELS = ("Crazing", "Inclusion", "Patches", "Pitted surface", "Rolled-in scale", "Scratches")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#9A6700", "#4D4D4D")


def export(fig: plt.Figure, output: Path, name: str) -> None:
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def show_image(ax: plt.Axes, root: Path, path: str) -> None:
    with Image.open(root / path) as image:
        ax.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def run_eda(root: Path, output: Path) -> None:
    images = pd.read_csv(output / "images.csv")
    histogram = pd.read_csv(output / "intensity_by_image.csv", index_col="path").loc[images.path]
    classes = [images[images.label.eq(label)] for label in CLASSES]
    figures = output / "figures"
    figures.mkdir(exist_ok=True)

    fig, axes = plt.subplots(6, 4, figsize=(8, 11), layout="constrained")
    fig.suptitle("NEU surface defects · representative samples")
    for name, rows, row_axes in zip(LABELS, classes, axes, strict=True):
        paths = rows.sample(n=min(4, len(rows)), random_state=SEED).path
        for ax, path in zip(row_axes, paths):
            show_image(ax, root, path)
            ax.set_title(Path(path).stem.rsplit("_", 1)[-1], fontsize=9)
        row_axes[0].set_ylabel(name, rotation=90)
    export(fig, figures, "representative_images")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    counts = [len(rows) for rows in classes]
    position = np.arange(len(LABELS))
    bars = axes[0].barh(position, counts, color=COLORS)
    axes[0].bar_label(bars, padding=4)
    axes[0].set(xlim=(0, max(counts) * 1.2), yticks=position, yticklabels=LABELS,
                title="Class distribution", xlabel="Image count")
    axes[0].invert_yaxis()
    dimensions = images.groupby(["width", "height"]).size()
    bars = axes[1].bar([f"{w} × {h}" for w, h in dimensions.index], dimensions, color="#0072B2")
    axes[1].bar_label(bars, padding=4)
    axes[1].set(title="Image dimensions", xlabel="Width × height (pixels)", ylabel="Image count",
                ylim=(0, max(dimensions) * 1.15))
    export(fig, figures, "class_counts_and_dimensions")

    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    intensity = {}
    for label, name, rows, color in zip(CLASSES, LABELS, classes, COLORS, strict=True):
        histogram_sum = histogram.loc[rows.path].sum(axis=0).to_numpy()
        intensity[label] = histogram_sum
        ax.plot(np.arange(256), histogram_sum / histogram_sum.sum(), label=name, color=color)
    ax.set(title="Grayscale pixel intensity by class", xlabel="Intensity (8-bit)", ylabel="Share of class pixels",
           xlim=(0, 255))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, ncols=2)
    export(fig, figures, "pixel_intensity")
    pd.DataFrame(intensity).rename_axis("intensity").to_csv(output / "intensity_by_class.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for ax, measure, name in zip(axes, ("brightness", "contrast"),
                                 ("Mean pixel intensity", "Pixel intensity standard deviation"), strict=True):
        plot = ax.boxplot([rows[measure] for rows in classes], orientation="horizontal",
                          tick_labels=LABELS, patch_artist=True, medianprops={"color": "white"})
        for patch, color in zip(plot["boxes"], COLORS, strict=True):
            patch.set_facecolor(color)
        ax.set(xlabel=f"{name} (8-bit levels)", title=f"Image {measure} by class")
        ax.invert_yaxis()
    export(fig, figures, "brightness_and_contrast")
    images.groupby("label")[["brightness", "contrast"]].describe().to_csv(output / "tonal_summary.csv")

    pairs = pd.read_csv(output / "duplicate_pairs.csv")
    if not pairs.empty:
        fig, axes = plt.subplots(len(pairs), 2, figsize=(7, 3.4 * len(pairs)),
                                 squeeze=False, layout="constrained")
        fig.suptitle("Exact and near-duplicate image pairs")
        for row, (left, right) in zip(pairs.itertuples(), axes, strict=True):
            for ax, path in ((left, row.first), (right, row.second)):
                show_image(ax, root, path)
                partition = path.split("/")[0]
                ax.set_title(f"{partition} / {Path(path).stem}", fontsize=10)
            left.set_ylabel(f"{row.kind.capitalize()} · r = {row.correlation:.3f}")
        export(fig, figures, "duplicate_review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/neu/original/NEU-DET"))
    parser.add_argument("--output", type=Path, default=Path("results/neu"))
    args = parser.parse_args()
    run_eda(args.root, args.output)
