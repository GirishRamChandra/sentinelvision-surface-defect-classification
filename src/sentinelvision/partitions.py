"""Prepare Task 03 partitions without opening held-out images."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .validate import SEED


def training_partitions(source: pd.DataFrame) -> pd.DataFrame:
    if source.path.duplicated().any() or set(source.split) != {"train", "validation", "excluded"}:
        raise ValueError("Expected the audited Task 02 manifest.")
    active = source[source.split.ne("excluded")]
    if active.groupby("group").split.nunique().gt(1).any():
        raise ValueError("A related group crosses the supplied partitions.")
    groups = active[active.split.eq("train")].drop_duplicates("group")
    _, validation = train_test_split(groups, test_size=0.2, random_state=SEED, stratify=groups.label)
    result = source.copy()
    result.loc[source.split.eq("validation"), "split"] = "test"
    result.loc[source.split.eq("train") & source.group.isin(validation.group), "split"] = "validation"
    return result


def prepare(source: Path, output: Path) -> None:
    original = pd.read_csv(source, keep_default_na=False)
    manifest = training_partitions(original)
    hashes = pd.read_csv(source.with_name("images.csv"), usecols=["path", "file_sha256", "pixel_sha256"])
    active = manifest[manifest.split.ne("excluded")].merge(hashes, on="path", validate="one_to_one", how="left")
    for key in ("group", "file_sha256", "pixel_sha256"):
        if active[key].isna().any() or active.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"Missing or overlapping {key}.")
    output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output / "manifest.csv", index=False)
    for split, rows in manifest.groupby("split"):
        rows.to_csv(output / f"{split}.csv", index=False)
    counts = manifest.groupby(["label", "split"]).size().unstack(fill_value=0)
    counts.to_csv(output / "counts.csv")
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/neu/manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/task03/splits"))
    args = parser.parse_args()
    prepare(args.source, args.output)
