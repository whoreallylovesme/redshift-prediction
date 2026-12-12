from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

CLASS_NAMES = ("STAR", "GALAXY", "QSO")


def load_labeled_role(cohort_dir: Path, role: str) -> object:
    if role not in {"train", "validation", "calibration"}:
        raise ValueError(f"training contour cannot read role {role}")
    columns = ["object_id", "target", "field", "component", "source", "role"]
    frame = pq.read_table(cohort_dir / f"{role}.parquet", columns=columns).to_pandas()
    if frame.empty or not frame.role.eq(role).all() or not frame.field.isin(["F", "S"]).all():
        raise ValueError(f"invalid labeled role {role}")
    if frame.object_id.duplicated().any() or not frame.target.isin([0, 1, 2]).all():
        raise ValueError(f"invalid IDs or targets in {role}")
    return frame


def class_weights(labels: np.ndarray, exponent: float = 1.0) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=3)
    if not len(labels) or (counts == 0).any():
        raise ValueError("class weights require all three nonempty classes")
    if not np.isfinite(exponent) or not 0 <= exponent <= 1:
        raise ValueError("class-weight exponent must be in [0, 1]")
    return ((len(labels) / (3.0 * counts)) ** exponent).astype(np.float64)


def apply_calibration(probabilities: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    parameters = np.asarray(parameters, dtype=np.float64)
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 3
        or parameters.shape != (3,)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.isfinite(parameters).all()
    ):
        raise ValueError("invalid calibration input")
    logits = np.log(np.clip(probabilities, 1e-8, 1.0))
    logits = logits / np.exp(parameters[0]) + np.array(
        [parameters[1], 0.0, parameters[2]]
    )[None, :]
    normalized = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return normalized / normalized.sum(axis=1, keepdims=True)


def fit_calibrator(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.shape != (len(labels), 3) or not len(labels):
        raise ValueError("calibration requires aligned Nx3 probabilities and labels")
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("invalid calibration labels")

    def objective(parameters: np.ndarray) -> float:
        calibrated = apply_calibration(probabilities, parameters)
        nll = -float(
            np.mean(np.log(np.maximum(calibrated[np.arange(len(labels)), labels], 1e-15)))
        )
        return nll + 1e-4 * float(np.mean(parameters**2))

    result = minimize(
        objective,
        np.zeros(3, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(np.log(0.25), np.log(4.0)), (-4.0, 4.0), (-4.0, 4.0)],
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"calibration optimization failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64)


def _probabilities(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != 3:
        raise ValueError("probabilities must be Nx3")
    total = probabilities.sum(axis=1)
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.isfinite(total).all()
        or (total <= 0).any()
    ):
        raise ValueError("invalid probabilities")
    return probabilities / total[:, None]


def classification_metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    probabilities = _probabilities(probabilities)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.shape != (len(labels), 3) or not len(labels):
        raise ValueError("nonempty aligned Nx3 probabilities required")
    prediction = probabilities.argmax(axis=1)
    matrix = confusion_matrix(labels, prediction, labels=[0, 1, 2])
    onehot = np.eye(3)[labels]
    per_class = []
    for target, name in enumerate(CLASS_NAMES):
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
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
        "brier": float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1))),
        "nll": nll,
        "confusion": matrix.tolist(),
        "per_class": per_class,
    }


def mean_field_balanced_accuracy(
    probabilities: np.ndarray, labels: np.ndarray, fields: np.ndarray
) -> float:
    probabilities = _probabilities(probabilities)
    labels = np.asarray(labels, dtype=np.int64)
    fields = np.asarray(fields).astype(str)
    if probabilities.shape != (len(labels), 3) or fields.shape != (len(labels),):
        raise ValueError("aligned probabilities, labels and fields required")
    prediction = probabilities.argmax(axis=1)
    values = []
    for field in ("F", "S"):
        selected = fields == field
        if not selected.any():
            raise ValueError(f"field {field} is absent")
        values.append(balanced_accuracy_score(labels[selected], prediction[selected]))
    return float(np.mean(values))


def select_candidate(records: dict[str, dict[str, object]]) -> str:
    if not records:
        raise ValueError("no candidates")
    return min(
        sorted(records),
        key=lambda name: (
            -float(records[name]["mean_field_balanced_accuracy"]),
            float(records[name]["nll"]),
            name,
        ),
    )
