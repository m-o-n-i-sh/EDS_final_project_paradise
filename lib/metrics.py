"""Classification and calibration metrics computed from raw logits."""

from __future__ import annotations

import numpy as np
from scipy.special import log_softmax, softmax
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def compute_metrics(logits: np.ndarray, labels: np.ndarray, class_names: list[str], n_bins: int = 15) -> dict:
    probs = softmax(logits, axis=1)
    preds = probs.argmax(axis=1)
    num_classes = len(class_names)
    one_hot = np.eye(num_classes)[labels]
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=range(num_classes), zero_division=0
    )
    # Macro-F1 averages over classes present in the ground truth, so evaluation sets that
    # lack some classes (e.g. PlantDoc has no Target Spot) are not penalised for them.
    present = np.unique(labels)
    return {
        "num_samples": int(len(labels)),
        "accuracy": float((preds == labels).mean()),
        "f1_macro": float(f1_score(labels, preds, average="macro", labels=present, zero_division=0)),
        "nll": float(-log_softmax(logits, axis=1)[np.arange(len(labels)), labels].mean()),
        "brier": float(((probs - one_hot) ** 2).sum(axis=1).mean()),
        "ece": expected_calibration_error(probs, labels, n_bins),
        "mean_confidence": float(probs.max(axis=1).mean()),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
            for name, p, r, f, s in zip(class_names, precision, recall, f1, support)
        },
        "confusion_matrix": confusion_matrix(labels, preds, labels=range(num_classes)).tolist(),
    }
