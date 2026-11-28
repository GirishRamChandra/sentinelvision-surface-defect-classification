"""Audit the extracted NEU archive and produce reproducible split manifests."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

CLASSES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
SEED = 42


def inspect_images(root: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[dict]]:
    rows, histograms, thumbnails, issues = [], [], [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "images" not in path.relative_to(root).parts:
            continue
        relative = path.relative_to(root)
        source_partition = relative.parts[0] if relative.parts[0] != "images" else ""
        label = path.parent.name
        if label not in CLASS_TO_INDEX or not path.stem.startswith(f"{label}_"):
            issues.append({"path": relative.as_posix(), "problem": "invalid classification label"})
            continue
        try:
            file_bytes = path.read_bytes()
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                rgb = np.asarray(image.convert("RGB"))
                gray = image.convert("L")
                pixels = np.asarray(gray)
                thumbnails.append(np.asarray(gray.resize((32, 32), Image.Resampling.BOX)))
                histograms.append(np.bincount(pixels.ravel(), minlength=256))
                rows.append({
                    "path": relative.as_posix(), "label": label, "class_index": CLASS_TO_INDEX[label],
                    "source_partition": source_partition, "width": width, "height": height,
                    "format": image.format, "mode": image.mode, "channels": len(image.getbands()),
                    "grayscale_equivalent": bool(np.all(rgb[..., 0] == rgb[..., 1]) and
                                                 np.all(rgb[..., 0] == rgb[..., 2])),
                    "brightness": float(pixels.mean()), "contrast": float(pixels.std()),
                    "file_sha256": hashlib.sha256(file_bytes).hexdigest(),
                    "pixel_sha256": hashlib.sha256(f"{width}x{height}:".encode() + rgb.tobytes()).hexdigest(),
                })
        except (OSError, ValueError, SyntaxError) as error:
            issues.append({"path": relative.as_posix(), "problem": f"image decode failed: {error}"})
    return pd.DataFrame(rows), np.asarray(histograms), np.asarray(thumbnails), issues


def annotation_issues(root: Path, images: pd.DataFrame) -> tuple[int, list[dict]]:
    expected = {
        (row.source_partition, Path(row.path).stem): row.label for row in images.itertuples()
    }
    annotations = sorted(root.glob("*/annotations/*.xml"))
    issues = []
    for path in annotations:
        partition = path.parent.parent.name
        label = expected.pop((partition, path.stem), None)
        try:
            document = ElementTree.parse(path)
            labels = {item.text for item in document.findall("./object/name")}
            if label is None:
                problem = "annotation has no image in this partition"
            elif labels != {label}:
                problem = f"annotation labels {sorted(str(item) for item in labels)} differ from {label}"
            elif Path(document.findtext("filename", "")).stem != path.stem:
                problem = "annotation filename differs from its XML stem"
            else:
                continue
        except ElementTree.ParseError as error:
            problem = f"invalid XML: {error}"
        issues.append({"path": path.relative_to(root).as_posix(), "problem": problem})
    if annotations:
        for partition, stem in sorted(expected):
            issues.append({"path": f"{partition}/annotations/{stem}.xml", "problem": "missing annotation"})
    return len(annotations), issues


def normalize(array: np.ndarray) -> np.ndarray:
    values = array.astype(np.float32).reshape(len(array), -1)
    values -= values.mean(axis=1, keepdims=True)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def duplicate_pairs(root: Path, images: pd.DataFrame, thumbnails: np.ndarray) -> pd.DataFrame:
    """Screen all pairs at 32 px and confirm strong correlations at original resolution."""
    vectors = normalize(thumbnails)
    candidates = np.triu(vectors @ vectors.T >= 0.95, k=1)
    exact_groups = defaultdict(list)
    for index, digest in enumerate(images.pixel_sha256):
        for other in exact_groups[digest]:
            candidates[other, index] = True
        exact_groups[digest].append(index)

    def load(path: str) -> np.ndarray:
        with Image.open(root / path) as image:
            return np.asarray(image.convert("L"))

    pairs = []
    for first, second in zip(*np.where(candidates), strict=True):
        a, b = images.iloc[first], images.iloc[second]
        exact = "file" if a.file_sha256 == b.file_sha256 else "pixels" if a.pixel_sha256 == b.pixel_sha256 else ""
        correlation = 1.0
        if not exact:
            if (a.width, a.height) != (b.width, b.height):
                continue
            left, right = normalize(np.stack([load(a.path), load(b.path)]))
            correlation = float(np.clip(left @ right, -1, 1))
            if correlation < 0.98:
                continue
        pairs.append((a.path, b.path, exact or "near", correlation,
                      a.source_partition != b.source_partition, a.label != b.label))
    return pd.DataFrame(pairs, columns=["first", "second", "kind", "correlation",
                                        "cross_source_partition", "cross_label"])


def make_manifest(images: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    groups = {path: path for path in images.path}

    def representative(path: str) -> str:
        while groups[path] != path:
            path = groups[path]
        return path

    for first, second in pairs[["first", "second"]].itertuples(index=False, name=None):
        left, right = sorted((representative(first), representative(second)))
        groups[right] = left
    manifest = images[["path", "label", "class_index", "source_partition"]].copy()
    manifest["group"] = manifest.path.map(representative)
    if manifest.groupby("group").label.nunique().gt(1).any():
        raise ValueError("Related images have conflicting class labels. Review duplicate_pairs.csv.")
    manifest["exclusion_reason"] = ""
    if manifest.source_partition.ne("").any():
        allowed = {"train", "validation", "test"}
        if not set(manifest.source_partition).issubset(allowed):
            raise ValueError("Unrecognized or mixed supplied partitions.")
        manifest["split"] = manifest.source_partition
        # Protect held-out images and keep each selected image in its supplied partition.
        priority = {"train": 0, "validation": 1, "test": 2}
        ranks = manifest.split.map(priority)
        excluded = ranks.lt(ranks.groupby(manifest.group).transform("max"))
        manifest.loc[excluded, "split"] = "excluded"
        manifest.loc[excluded, "exclusion_reason"] = "related image in a held-out source partition"
    else:
        unique = manifest.drop_duplicates("group")
        train, held_out = train_test_split(unique, test_size=0.30, stratify=unique.label, random_state=SEED)
        validation, test = train_test_split(held_out, test_size=0.5, stratify=held_out.label, random_state=SEED)
        assignments = {group: name for name, table in
                       (("train", train), ("validation", validation), ("test", test)) for group in table.group}
        manifest["split"] = manifest.group.map(assignments)
    if manifest[manifest.split.ne("excluded")].groupby("group").split.nunique().gt(1).any():
        raise ValueError("Related images cross the supplied splits. Review duplicate_pairs.csv.")
    return manifest


def audit(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    images, histograms, thumbnails, issues = inspect_images(root)
    if images.empty:
        raise ValueError(f"No valid images found under {root}")
    pairs = duplicate_pairs(root, images, thumbnails)
    annotation_count, annotation_findings = annotation_issues(root, images)
    images.to_csv(output / "images.csv", index=False)
    pairs.to_csv(output / "duplicate_pairs.csv", index=False)
    pd.DataFrame(histograms, index=images.path).to_csv(output / "intensity_by_image.csv")
    summary = {
        "images": len(images), "benchmark_difference": len(images) - 1800,
        "class_counts": dict(Counter(images.label)),
        "image_properties": images.groupby(["width", "height", "format", "mode", "channels"])
        .size().rename("count").reset_index().to_dict("records"),
        "grayscale_equivalent_count": int(images.grayscale_equivalent.sum()),
        "image_issues": issues, "annotations": annotation_count, "annotation_issues": annotation_findings,
        "duplicate_pair_counts": dict(Counter(pairs.kind)),
        "cross_partition_pairs": int(pairs.cross_source_partition.sum()),
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if issues or set(images.label) != set(CLASSES):
        raise ValueError("Invalid images or missing classes. Review summary.json.")
    manifest = make_manifest(images, pairs)
    manifest.to_csv(output / "manifest.csv", index=False)
    summary["split_sizes"] = {}
    for split, partition in manifest.groupby("split"):
        partition.to_csv(output / f"{split}.csv", index=False)
        summary["split_sizes"][split] = dict(Counter(partition.label))
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/neu/original/NEU-DET"))
    parser.add_argument("--output", type=Path, default=Path("results/neu"))
    args = parser.parse_args()
    audit(args.root, args.output)
