"""Verify Task 03 inputs and reproduce selected internal validation scores."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from .acquire import sha256
from .dataset import make_loader
from .eval_metrics import classification
from .inference import Predictor
from .networks import ARCHITECTURES
from .partitions import training_partitions
from .validate import CLASS_TO_INDEX


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_artifacts(root: Path, task02: Path, task03: Path, checkpoints: Path) -> dict:
    manifest = task03 / "splits/manifest.csv"
    source = pd.read_csv(task02 / "manifest.csv", keep_default_na=False)
    rows = pd.read_csv(manifest, keep_default_na=False)
    pd.testing.assert_frame_equal(rows, training_partitions(source))
    require(rows.split.value_counts().to_dict() == {"train": 1150, "validation": 289, "test": 360, "excluded": 1},
            "Unexpected partition counts.")
    require(rows.label.map(CLASS_TO_INDEX).equals(rows.class_index), "Class mapping mismatch.")
    for split, subset in rows.groupby("split"):
        pd.testing.assert_frame_equal(subset.reset_index(drop=True), pd.read_csv(
            task03 / "splits" / f"{split}.csv", keep_default_na=False
        ))
    inventory = pd.read_csv(task02 / "images.csv")
    joined = rows.merge(inventory, on=["path", "label", "class_index", "source_partition"],
                        validate="one_to_one", how="left")
    provenance = json.loads((root.parent.parent / "provenance.json").read_text())
    originals = root.parent
    require(sha256(originals.parent / provenance["archive"]) == provenance["archive_sha256"],
            "Original archive digest differs from provenance.")
    require(len(provenance["file_sha256"]) == 3600, "Unexpected original file count.")
    for relative, digest in provenance["file_sha256"].items():
        require(sha256(originals / relative) == digest, f"Original file changed: {relative}")
    active = joined[joined.split.ne("excluded")]
    for field in ("group", "file_sha256", "pixel_sha256"):
        require(active[field].notna().all() and active.groupby(field).split.nunique().max() == 1,
                f"Missing or crossing {field}.")
    split_by_path = rows.set_index("path").split
    for pair in pd.read_csv(task02 / "duplicate_pairs.csv").itertuples():
        first, second = split_by_path[pair.first], split_by_path[pair.second]
        require(first == second or "excluded" in (first, second), "Identified related pair crosses active partitions.")

    reflections = {}
    for row in active.itertuples():
        path = root / row.path
        require(row.file_sha256 == provenance["file_sha256"][f"{root.name}/{row.path}"],
                f"Image inventory digest mismatch: {row.path}")
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        prefix = f"{rgb.shape[1]}x{rgb.shape[0]}:".encode()
        require(hashlib.sha256(prefix + rgb.tobytes()).hexdigest() == row.pixel_sha256,
                f"Decoded pixel digest mismatch: {row.path}")
        key = min(hashlib.sha256(prefix + reflection.tobytes()).hexdigest()
                  for reflection in (rgb, rgb[::-1], rgb[:, ::-1], rgb[::-1, ::-1]))
        require(reflections.setdefault(key, row.split) == row.split,
                f"Exact reflected image crosses active partitions: {row.path}")

    selection = json.loads((task03 / "selection.json").read_text())
    checkpoint_records, best_rows = {}, {}
    for name in ARCHITECTURES:
        summary = json.loads((task03 / name / "summary.json").read_text())
        history = pd.read_csv(task03 / name / "history.csv")
        require(len(history) == summary["epochs"] and
                int(history.loc[history.val_macro_f1.idxmax(), "epoch"]) == summary["best"]["epoch"],
                f"History selection mismatch: {name}")
        folder = checkpoints / name
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        latest = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
        require(best["best"] == summary["best"] == latest["best"], f"Checkpoint best record mismatch: {name}")
        require(best["metadata"] == latest["metadata"] and best["metadata"]["architecture"] == name
                and best["metadata"]["manifest_sha256"] == sha256(manifest)
                and len(latest["history"]) == len(history), f"Checkpoint provenance mismatch: {name}")
        if best["best"]["epoch"] == len(history):
            require(all(torch.equal(value, latest["model"][key]) for key, value in best["model"].items()),
                    f"Final best weights differ from latest weights: {name}")
        checkpoint_records[name] = {"best_sha256": sha256(folder / "best.pt"),
                                    "latest_sha256": sha256(folder / "latest.pt"),
                                    "best_epoch": best["best"]["epoch"]}
        best_rows[name] = best["best"]
    winner = max(ARCHITECTURES, key=lambda name: best_rows[name]["val_macro_f1"])
    require(winner == selection["architecture"] == "resnet18" and selection["best"] == best_rows[winner],
            "Original selection record disagrees with internal validation ranking.")
    return {"counts": {key: int(value) for key, value in rows.split.value_counts().items()},
            "manifest_sha256": sha256(manifest), "selection_sha256": sha256(task03 / "selection.json"),
            "checks": ["source files and archive SHA-256", "deterministic partition replay",
                       "manifest class order and individual split CSVs", "identified related pairs and groups",
                       "file, pixel and exact reflected image overlap", "checkpoint metadata and validation selection"],
            "checkpoints": checkpoint_records, "selected_model": winner}


def audit(root: Path, task02: Path, task03: Path, checkpoints: Path, device: str, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    record = output / "integrity_audit.json"
    try:
        result = verify_artifacts(root, task02, task03, checkpoints)
        reproduced = {}
        for name in ARCHITECTURES:
            predictor = Predictor(checkpoints / name / "best.pt", name, device)
            loader = make_loader(root, task03 / "splits/manifest.csv", "validation",
                                 image_size=predictor.image_size, channels=predictor.channels)
            actual, predicted = [], []
            for images, labels in loader:
                # Match Task 03's CUDA precision for the validation replay.
                with torch.autocast("cuda", dtype=torch.float16, enabled=predictor.device.type == "cuda"):
                    logits = predictor.logits(images)
                require(bool(torch.isfinite(logits).all()), f"Nonfinite validation logits: {name}")
                predicted.extend(logits.argmax(1).tolist())
                actual.extend(labels.tolist())
            scores = classification(actual, predicted)
            saved = json.loads((task03 / name / "summary.json").read_text())["best"]
            if predictor.device.type == "cuda":
                require(all(abs(value - saved[f"val_{key}"]) < 1e-8
                            for key, value in scores.items() if key != "weighted_f1"),
                        f"Internal validation replay disagrees with training history: {name}")
            reproduced[name] = scores
        result.update(status="passed", device=device, internal_validation_replay=reproduced,
                      training_code_review=[
                          "Trainer constructs train and internal validation loaders only; test is absent from its run path.",
                          "Reflections are training-only and need no fitting; evaluation uses resize and fixed normalization.",
                          "Checkpoint selection and early stopping use internal validation macro F1; metric replay uses sklearn.",
                      ], limitation="Audit covers repository artifacts and known similarity groups, not unavailable acquisition lineage.")
    except Exception as error:
        record.write_text(json.dumps({"status": "failed", "error": str(error)}, indent=2) + "\n")
        raise
    record.write_text(json.dumps(result, indent=2) + "\n")
    return result
