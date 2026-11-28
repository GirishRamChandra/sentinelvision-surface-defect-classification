"""Evaluation, stratified bootstrap and confidence metrics."""
import numpy as np
from sklearn import metrics as sk

from .validate import CLASSES

INDICES = np.arange(len(CLASSES))


def classification(actual, predicted) -> dict[str, float]:
    precision, recall, f1, support = sk.precision_recall_fscore_support(
        actual, predicted, labels=INDICES, zero_division=0
    )
    return {"accuracy": float(np.mean(np.asarray(actual) == predicted)), "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()), "macro_f1": float(f1.mean()),
            "weighted_f1": float(np.average(f1, weights=support))}


def probability_metrics(actual, probabilities):
    actual = np.asarray(actual)
    scores = classification(actual, probabilities.argmax(axis=1))
    scores["log_loss"] = float(sk.log_loss(actual, probabilities, labels=INDICES))
    scores["roc_auc_macro_ovr"] = float(sk.roc_auc_score(actual, probabilities, multi_class="ovr", labels=INDICES))
    return scores


def bootstrap(actual, predicted, repeats=2000, seed=42):
    if repeats < 1:
        raise ValueError("Use at least one bootstrap replicate.")
    rng = np.random.default_rng(seed)
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    groups = [np.flatnonzero(actual == label) for label in INDICES]
    # Preserve class counts. Sample the empirical predicted-class distribution within each class.
    matrix = sk.confusion_matrix(actual, predicted, labels=INDICES)
    replicas = np.stack([
        rng.multinomial(len(group), row / len(group), size=repeats)
        for group, row in zip(groups, matrix, strict=True)
    ], axis=1)
    true_positive = np.diagonal(replicas, axis1=1, axis2=2)
    accuracy = true_positive.sum(axis=1) / len(actual)
    macro_f1 = (2 * true_positive / (replicas.sum(axis=1) + replicas.sum(axis=2)).clip(min=1)).mean(axis=1)
    return {"repeats": repeats, "seed": seed, "method": "class-stratified percentile bootstrap",
            "accuracy_95_ci": np.quantile(accuracy, [0.025, 0.975]).tolist(),
            "macro_f1_95_ci": np.quantile(macro_f1, [0.025, 0.975]).tolist()}


def calibration(actual, probabilities, bins=15):
    if bins < 1:
        raise ValueError("Use at least one calibration bin.")
    confidence = probabilities.max(axis=1)
    correct = np.asarray(actual) == probabilities.argmax(axis=1)
    assignment = np.minimum((confidence * bins).astype(int), bins - 1)
    records = []
    for index in range(bins):
        mask = assignment == index
        count = int(mask.sum())
        records.append({"lower": index / bins, "upper": (index + 1) / bins, "count": count,
                        "accuracy": float(correct[mask].mean()) if count else None,
                        "confidence": float(confidence[mask].mean()) if count else None})
    ece = sum(row["count"] * abs(row["accuracy"] - row["confidence"]) for row in records if row["count"])
    onehot = np.eye(len(CLASSES))[actual]
    summary = {"ece": float(ece / len(correct)), "bins": bins,
               "brier": float(np.square(probabilities - onehot).sum(axis=1).mean()),
               "correct": int(correct.sum()), "incorrect": int((~correct).sum()),
               "mean_correct_confidence": float(confidence[correct].mean()) if correct.any() else None,
               "mean_incorrect_confidence": float(confidence[~correct].mean()) if (~correct).any() else None}
    return summary, records


def coverage_curve(actual, probabilities):
    confidence = probabilities.max(axis=1)
    correct = np.asarray(actual) == probabilities.argmax(axis=1)
    order = np.argsort(-confidence, kind="stable")
    scores = confidence[order]
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
    return {"threshold": scores[ends], "coverage": (ends + 1) / len(scores),
            "accuracy": np.cumsum(correct[order])[ends] / (ends + 1)}
