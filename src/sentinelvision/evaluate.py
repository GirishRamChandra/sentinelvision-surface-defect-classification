"""Audit and evaluate the frozen Task 03 classifiers and selected ResNet-18."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn import metrics as sk
import torch
import torchvision

from .dataset import make_loader
from .eval_metrics import INDICES, bootstrap, calibration, classification, coverage_curve, probability_metrics
from .evaluation_audit import audit
from .gradcam import explain_image
from .inference import Predictor
from .robustness import SEVERITIES, perturb
from .validate import CLASSES


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def probabilities(logits: torch.Tensor) -> np.ndarray:
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Inference returned nonfinite logits.")
    return logits.double().softmax(dim=1).cpu().numpy()


def infer(predictor: Predictor, root: Path, manifest: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    loader = make_loader(root, manifest, split, image_size=predictor.image_size,
                         channels=predictor.channels, pin_memory=predictor.device.type == "cuda")
    outputs, labels = [], []
    for batch, actual in loader:
        outputs.append(probabilities(predictor.logits(batch)))
        labels.append(actual.numpy())
    return np.concatenate(labels), np.concatenate(outputs)


def benchmark(predictor: Predictor, repeats: int = 100, warmup: int = 25) -> dict:
    device = predictor.device
    cuda = device.type == "cuda"
    batch = torch.zeros((1, predictor.channels, predictor.image_size, predictor.image_size),
                        device=device).contiguous(memory_format=torch.channels_last)
    for _ in range(warmup):
        predictor.logits(batch)
    if cuda:
        torch.cuda.synchronize(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        predictor.logits(batch)
        if cuda:
            torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
    cost = {"latency_median_ms": float(np.median(samples)), "latency_p95_ms": float(np.percentile(samples, 95)),
            "latency_mean_ms": float(np.mean(samples)), "latency_repeats": repeats, "warmup": warmup,
            "latency_batch": 1, "memory_batch": 32, "precision": "FP32",
            "peak_allocated_bytes": None, "peak_reserved_bytes": None}
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        memory_input = batch.repeat(32, 1, 1, 1).contiguous(memory_format=torch.channels_last)
        predictor.logits(memory_input)
        torch.cuda.synchronize(device)
        cost.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return cost


def save_model_results(output: Path, rows: pd.DataFrame, actual: np.ndarray, scores: np.ndarray,
                       cost: dict, seed: int) -> dict:
    output.mkdir(exist_ok=True)
    predicted = scores.argmax(axis=1)
    per_image = pd.DataFrame({"source": rows.path, "actual": rows.label, "predicted": np.asarray(CLASSES)[predicted],
                              "confidence": scores.max(axis=1), "correct": actual == predicted})
    for index, label in enumerate(CLASSES):
        per_image[f"score_{label}"] = scores[:, index]
    per_image.to_csv(output / "predictions.csv", index=False)
    matrix = sk.confusion_matrix(actual, predicted, labels=INDICES)
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).rename_axis("actual").to_csv(output / "confusion.csv")
    precision, recall, f1, support = sk.precision_recall_fscore_support(
        actual, predicted, labels=INDICES, zero_division=0
    )
    records = []
    for index, label in enumerate(CLASSES):
        fpr, tpr, _ = sk.roc_curve(actual == index, scores[:, index])
        records.append(pd.DataFrame({"label": label, "fpr": fpr, "tpr": tpr}))
    pd.concat(records, ignore_index=True).to_csv(output / "roc.csv", index=False)
    auc = sk.roc_auc_score(actual, scores, multi_class="ovr", average=None, labels=INDICES)
    pd.DataFrame({"label": CLASSES, "precision": precision, "recall": recall, "f1": f1,
                  "support": support, "auc_ovr": auc}).to_csv(output / "per_class.csv", index=False)
    result = {**probability_metrics(actual, scores), "correct": int(np.trace(matrix)),
              "incorrect": int(len(actual) - np.trace(matrix)), **cost}
    write_json(output / "metrics.json", {**result, "bootstrap": bootstrap(actual, predicted, seed=seed)})
    return result


def confidence_analysis(predictor, root, manifest, actual, scores, output):
    validation_actual, validation_scores = infer(predictor, root, manifest, "validation")
    validation, _ = calibration(validation_actual, validation_scores)
    test, bins = calibration(actual, scores)
    pd.DataFrame(bins).to_csv(output / "reliability.csv", index=False)
    pd.DataFrame(coverage_curve(actual, scores)).to_csv(output / "coverage.csv", index=False)
    write_json(output / "calibration.json", {
        "internal_validation_raw": validation, "held_out_raw": test, "held_out_calibrated": None,
        "temperature_scaling": "skipped: perfect internal validation classification supplies no observed errors",
        "abstention_threshold": None,
    })


def explanation_examples(predictor, root, rows, actual, scores, output, checkpoint, seed):
    destination = output / "explanations"
    destination.mkdir(exist_ok=True)
    predicted = scores.argmax(axis=1)
    selected = set()
    for label in INDICES:
        matches = np.flatnonzero(actual == label)
        first = min(matches, key=lambda index: rows.path.iloc[index])
        selected.add(first)
    selected.update(np.flatnonzero(actual != predicted))
    # Use a separately loaded model to protect the evaluation checkpoint.
    randomized = Predictor(checkpoint, "resnet18", str(predictor.device))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        randomized.model.layer4[-1].conv2.cpu().reset_parameters()
        randomized.model.fc.cpu().reset_parameters()
    randomized.model.to(predictor.device, memory_format=torch.channels_last).eval()

    records = []
    for index in sorted(selected, key=lambda item: rows.path.iloc[item]):
        source = root / rows.path.iloc[index]
        explanation = explain_image(predictor, source)
        alternative = (predicted[index] + 1) % len(CLASSES)
        other = explain_image(predictor, source, target=int(alternative))
        random_map = explain_image(randomized, source, target=int(predicted[index]))
        stem = source.stem
        with Image.open(source) as image:
            image.convert("RGB").save(destination / f"{stem}_original.png")
            expected = (image.height, image.width)
        for item in (explanation, other, random_map):
            heat = item.heatmap
            if heat.shape != expected or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1:
                raise ValueError(f"Invalid Grad-CAM output for {source}")
        if explanation.predicted != CLASSES[predicted[index]] or other.target != CLASSES[alternative]:
            raise ValueError("Explanation class mismatch.")
        np.save(destination / f"{stem}_heatmap.npy", explanation.heatmap)
        Image.fromarray(np.rint(255 * explanation.heatmap).astype(np.uint8)).save(destination / f"{stem}_heatmap.png")
        explanation.overlay.save(destination / f"{stem}_overlay.png")
        random_map.overlay.save(destination / f"{stem}_randomized_overlay.png")
        records.append({"source": rows.path.iloc[index], "stem": stem,
                        "actual": CLASSES[actual[index]], "predicted": explanation.predicted,
                        "confidence": float(scores[index, predicted[index]]), "target": explanation.target,
                        "alternate_target": other.target,
                        "target_change_mae": float(np.mean(np.abs(explanation.heatmap - other.heatmap))),
                        "randomized_change_mae": float(np.mean(np.abs(explanation.heatmap - random_map.heatmap))),
                        "height": expected[0], "width": expected[1]})
    table = pd.DataFrame(records)
    if not (table.target_change_mae.gt(1e-6).any() and table.randomized_change_mae.gt(1e-6).any()):
        raise ValueError("Grad-CAM sensitivity sanity check failed.")
    table.to_csv(destination / "examples.csv", index=False)
    write_json(destination / "verification.json", {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "layer": "layer4[-1].conv2", "randomized_layers": ["layer4[-1].conv2", "fc"], "seed": seed,
        "examples": len(table), "misclassified_examples": int((table.actual != table.predicted).sum()),
        "target_responsive": int(table.target_change_mae.gt(1e-6).sum()),
        "randomization_responsive": int(table.randomized_change_mae.gt(1e-6).sum()),
        "mean_target_change_mae": float(table.target_change_mae.mean()),
        "mean_randomization_change_mae": float(table.randomized_change_mae.mean()),
    })


def robustness_sweep(predictor, root, rows, actual, clean, output, seed):
    records = []
    for kind, severities in SEVERITIES.items():
        for level, severity in enumerate(severities, start=1):
            predictions = []
            for start in range(0, len(rows), 32):
                images = []
                for index in range(start, min(start + 32, len(rows))):
                    with Image.open(root / rows.path.iloc[index]) as image:
                        distorted = perturb(image, kind, severity, seed=seed + index)
                    images.append(predictor.transform(distorted))
                predictions.extend(predictor.logits(torch.stack(images)).argmax(1).tolist())
            scores = classification(actual, predictions)
            records.append({"perturbation": kind, "level": level, "severity": severity, **scores,
                            "accuracy_drop": clean["accuracy"] - scores["accuracy"],
                            "macro_f1_drop": clean["macro_f1"] - scores["macro_f1"]})
        print(f"Robustness complete: {kind}", flush=True)
    pd.DataFrame(records).to_csv(output / "robustness.csv", index=False)


def evaluate(root: Path, task02: Path, task03: Path, checkpoints: Path, output: Path, device: str, seed: int):
    checked = audit(root, task02, task03, checkpoints, device, output)
    manifest = task03 / "splits/manifest.csv"
    rows = pd.read_csv(manifest).query("split == 'test'").reset_index(drop=True)
    results = []
    for architecture in checked["checkpoints"]:
        checkpoint = checkpoints / architecture / "best.pt"
        predictor = Predictor(checkpoint, architecture, device)
        actual, scores = infer(predictor, root, manifest, "test")
        np.testing.assert_array_equal(actual, rows.class_index.to_numpy())
        cost = {**benchmark(predictor), "checkpoint_bytes": checkpoint.stat().st_size,
                "parameters": predictor.parameters}
        result = save_model_results(output / architecture, rows, actual, scores, cost, seed)
        results.append({"architecture": architecture, **result})
        print(f"{architecture}: {result['correct']}/{len(actual)} correct", flush=True)
        if architecture == checked["selected_model"]:
            confidence_analysis(predictor, root, manifest, actual, scores, output)
            explanation_examples(predictor, root, rows, actual, scores, output, checkpoint, seed)
            robustness_sweep(predictor, root, rows, actual, result, output, seed)
        del predictor
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(results).to_csv(output / "comparison.csv", index=False)
    write_json(output / "run.json", {
        "selected": checked["selected_model"], "device": device, "torch": str(torch.__version__),
        "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
        "seed": seed, "test_images": len(rows),
        "benchmark": "FP32 batch-one forward on resident input, host wall clock, synchronized CUDA after each forward",
        "memory": "Batch-32 forward, PyTorch peak allocator memory with model resident; includes live model and tensors",
        "robustness_severities": SEVERITIES,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/neu/original/NEU-DET"))
    parser.add_argument("--task02", type=Path, default=Path("results/neu"))
    parser.add_argument("--task03", type=Path, default=Path("results/task03"))
    parser.add_argument("--checkpoints", type=Path, default=Path("models/task03"))
    parser.add_argument("--output", type=Path, default=Path("results/task04"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.root, args.task02, args.task03, args.checkpoints, args.output, args.device, args.seed)
