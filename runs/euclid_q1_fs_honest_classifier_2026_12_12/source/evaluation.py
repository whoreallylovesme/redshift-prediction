from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix

from source.training import classification_metrics


def _normalized(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 3
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities.sum(axis=1) <= 0).any()
    ):
        raise ValueError("invalid Nx3 probabilities")
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _statistics(
    probabilities: np.ndarray, labels: np.ndarray, components: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrices = []
    counts = []
    brier = []
    nll = []
    for component in np.unique(components):
        selected = components == component
        prediction = probabilities[selected].argmax(axis=1)
        matrices.append(confusion_matrix(labels[selected], prediction, labels=[0, 1, 2]))
        counts.append(int(selected.sum()))
        onehot = np.eye(3)[labels[selected]]
        brier.append(float(np.sum((probabilities[selected] - onehot) ** 2)))
        nll.append(
            -float(
                np.log(
                    np.maximum(
                        probabilities[selected, labels[selected]],
                        1e-15,
                    )
                ).sum()
            )
        )
    return np.asarray(matrices), np.asarray(counts), np.asarray(brier), np.asarray(nll)


def _sampled(
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], draws: np.ndarray
) -> dict[str, np.ndarray]:
    matrices, _, brier, nll = statistics
    confusion = matrices[draws].sum(axis=1)
    count = confusion.sum(axis=(1, 2))
    support = confusion.sum(axis=2)
    recall = np.divide(
        np.diagonal(confusion, axis1=1, axis2=2),
        support,
        out=np.full((len(draws), 3), np.nan),
        where=support > 0,
    )
    present = support > 0
    balanced = np.divide(
        np.nansum(recall, axis=1),
        present.sum(axis=1),
        out=np.full(len(draws), np.nan),
        where=present.sum(axis=1) > 0,
    )
    return {
        "accuracy": np.trace(confusion, axis1=1, axis2=2) / count,
        "balanced_accuracy": balanced,
        "brier": brier[draws].sum(axis=1) / count,
        "nll": nll[draws].sum(axis=1) / count,
        "per_class_recall": recall,
    }


def _interval(values: np.ndarray) -> list[float | None]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return [None, None]
    return np.percentile(values, [2.5, 97.5]).tolist()


def paired_bootstrap(
    first: np.ndarray,
    second: np.ndarray,
    labels: np.ndarray,
    components: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict[str, object]:
    first = _normalized(first)
    second = _normalized(second)
    labels = np.asarray(labels, dtype=np.int64)
    components = np.asarray(components, dtype=np.int64)
    if (
        first.shape != second.shape
        or first.shape != (len(labels), 3)
        or components.shape != (len(labels),)
        or not len(labels)
        or draws < 1
    ):
        raise ValueError("invalid paired bootstrap inputs")
    unique = np.unique(components)
    draw_indices = np.random.default_rng(seed).integers(
        0, len(unique), size=(draws, len(unique))
    )
    sampled_first = _sampled(_statistics(first, labels, components), draw_indices)
    sampled_second = _sampled(_statistics(second, labels, components), draw_indices)
    point_first = classification_metrics(first, labels)
    point_second = classification_metrics(second, labels)
    result: dict[str, object] = {
        "components": len(unique),
        "draws": draws,
        "seed": seed,
    }
    for key in ("accuracy", "balanced_accuracy", "brier", "nll"):
        difference = sampled_first[key] - sampled_second[key]
        result[key] = {
            "first": point_first[key],
            "second": point_second[key],
            "difference": point_first[key] - point_second[key],
            "difference_ci95": _interval(difference),
        }
    per_class = []
    for target, name in enumerate(("STAR", "GALAXY", "QSO")):
        difference = (
            sampled_first["per_class_recall"][:, target]
            - sampled_second["per_class_recall"][:, target]
        )
        per_class.append(
            {
                "class": name,
                "first": point_first["per_class"][target]["recall"],
                "second": point_second["per_class"][target]["recall"],
                "difference": point_first["per_class"][target]["recall"]
                - point_second["per_class"][target]["recall"],
                "difference_ci95": _interval(difference),
            }
        )
    result["per_class_recall"] = per_class
    return result


def reliability_bins(
    probabilities: np.ndarray, labels: np.ndarray, *, bins: int = 10
) -> dict[str, object]:
    probabilities = _normalized(probabilities)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.shape != (len(labels), 3) or not len(labels) or bins < 1:
        raise ValueError("invalid reliability inputs")
    result = {}
    for target, name in enumerate(("STAR", "GALAXY", "QSO")):
        confidence = probabilities[:, target]
        indices = np.minimum((confidence * bins).astype(int), bins - 1)
        records = []
        ece = 0.0
        for index in range(bins):
            selected = indices == index
            count = int(selected.sum())
            mean_confidence = float(confidence[selected].mean()) if count else None
            observed = float((labels[selected] == target).mean()) if count else None
            if count:
                ece += count / len(labels) * abs(mean_confidence - observed)
            records.append(
                {
                    "lower": index / bins,
                    "upper": (index + 1) / bins,
                    "n": count,
                    "mean_confidence": mean_confidence,
                    "observed_fraction": observed,
                }
            )
        result[name] = {"class": name, "ece": float(ece), "bins": records}
    return result
