from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def balanced_accuracy(
    labels: NDArray[np.float64] | NDArray[np.int64],
    prediction: NDArray[np.float64] | NDArray[np.int64],
) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    matrix = confusion_matrix(labels, prediction, labels=[0, 1, 2])
    support = matrix.sum(axis=1)
    recall = np.divide(np.diag(matrix), support, out=np.zeros(3), where=support > 0)
    return float(recall[support > 0].mean())


def classification_metrics(
    probabilities: NDArray[np.float64], labels: NDArray[np.int64]
) -> dict[str, object]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.ndim != 2 or probabilities.shape[1] != 3 or len(labels) != len(probabilities):
        raise ValueError("Aligned Nx3 probabilities and labels required")
    if not len(labels):
        raise ValueError("Metrics require a nonempty sample")
    total = probabilities.sum(axis=1)
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.isfinite(total).all()
        or (total <= 0).any()
    ):
        raise ValueError("Invalid classification probabilities")
    probabilities = probabilities / total[:, None]
    prediction = probabilities.argmax(axis=1)
    matrix = confusion_matrix(labels, prediction, labels=[0, 1, 2])
    onehot = np.eye(3)[labels]
    per_class = []
    for target, name in enumerate(("STAR", "GALAXY", "QSO")):
        binary = labels == target
        per_class.append(
            {
                "class": name,
                "n": int(binary.sum()),
                "precision": float(
                    precision_score(binary, prediction == target, zero_division=0)
                ),
                "recall": float(recall_score(binary, prediction == target, zero_division=0)),
                "f1": float(f1_score(binary, prediction == target, zero_division=0)),
                "pr_auc": float(average_precision_score(binary, probabilities[:, target]))
                if binary.any()
                else None,
                "roc_auc": float(roc_auc_score(binary, probabilities[:, target]))
                if binary.any() and (~binary).any()
                else None,
            }
        )
    nll = -float(
        np.mean(np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-15)))
    )
    return {
        "n": len(labels),
        "accuracy": float(accuracy_score(labels, prediction)),
        "balanced_accuracy": balanced_accuracy(labels, prediction),
        "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
        "brier": float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1))),
        "nll": nll,
        "confusion": matrix.tolist(),
        "per_class": per_class,
    }
