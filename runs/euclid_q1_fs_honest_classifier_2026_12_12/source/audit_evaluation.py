from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.audit_training import compare, metrics  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _normalized(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _stats(
    probabilities: np.ndarray, labels: np.ndarray, components: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrices = []
    brier = []
    nll = []
    for component in np.unique(components):
        selected = components == component
        prediction = probabilities[selected].argmax(axis=1)
        matrices.append(confusion_matrix(labels[selected], prediction, labels=[0, 1, 2]))
        onehot = np.eye(3)[labels[selected]]
        brier.append(float(np.sum((probabilities[selected] - onehot) ** 2)))
        nll.append(
            -float(
                np.log(np.maximum(probabilities[selected, labels[selected]], 1e-15)).sum()
            )
        )
    return np.asarray(matrices), np.asarray(brier), np.asarray(nll)


def _draw(
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray], indices: np.ndarray
) -> dict[str, np.ndarray]:
    matrices, brier, nll = statistics
    confusion = matrices[indices].sum(axis=1)
    count = confusion.sum(axis=(1, 2))
    support = confusion.sum(axis=2)
    recall = np.divide(
        np.diagonal(confusion, axis1=1, axis2=2),
        support,
        out=np.full((len(indices), 3), np.nan),
        where=support > 0,
    )
    present = support > 0
    balanced = np.divide(
        np.nansum(recall, axis=1),
        present.sum(axis=1),
        out=np.full(len(indices), np.nan),
        where=present.sum(axis=1) > 0,
    )
    return {
        "accuracy": np.trace(confusion, axis1=1, axis2=2) / count,
        "balanced_accuracy": balanced,
        "brier": brier[indices].sum(axis=1) / count,
        "nll": nll[indices].sum(axis=1) / count,
        "per_class_recall": recall,
    }


def _interval(values: np.ndarray) -> list[float | None]:
    finite = np.asarray(values)[np.isfinite(values)]
    return np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [None, None]


def bootstrap(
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
    unique = np.unique(components)
    indices = np.random.default_rng(seed).integers(0, len(unique), size=(draws, len(unique)))
    sampled_first = _draw(_stats(first, labels, components), indices)
    sampled_second = _draw(_stats(second, labels, components), indices)
    point_first = metrics(first, labels)
    point_second = metrics(second, labels)
    result: dict[str, object] = {"components": len(unique), "draws": draws, "seed": seed}
    for key in ("accuracy", "balanced_accuracy", "brier", "nll"):
        difference = sampled_first[key] - sampled_second[key]
        result[key] = {
            "first": point_first[key],
            "second": point_second[key],
            "difference": point_first[key] - point_second[key],
            "difference_ci95": _interval(difference),
        }
    recalls = []
    for target, name in enumerate(("STAR", "GALAXY", "QSO")):
        difference = (
            sampled_first["per_class_recall"][:, target]
            - sampled_second["per_class_recall"][:, target]
        )
        recalls.append(
            {
                "class": name,
                "first": point_first["per_class"][target]["recall"],
                "second": point_second["per_class"][target]["recall"],
                "difference": point_first["per_class"][target]["recall"]
                - point_second["per_class"][target]["recall"],
                "difference_ci95": _interval(difference),
            }
        )
    result["per_class_recall"] = recalls
    return result


def reliability(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    probabilities = _normalized(probabilities)
    result = {}
    for target, name in enumerate(("STAR", "GALAXY", "QSO")):
        confidence = probabilities[:, target]
        indices = np.minimum((confidence * 10).astype(int), 9)
        bins = []
        ece = 0.0
        for index in range(10):
            selected = indices == index
            count = int(selected.sum())
            mean_confidence = float(confidence[selected].mean()) if count else None
            observed = float((labels[selected] == target).mean()) if count else None
            if count:
                ece += count / len(labels) * abs(mean_confidence - observed)
            bins.append(
                {
                    "lower": index / 10,
                    "upper": (index + 1) / 10,
                    "n": count,
                    "mean_confidence": mean_confidence,
                    "observed_fraction": observed,
                }
            )
        result[name] = {"class": name, "ece": float(ece), "bins": bins}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-audit", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = json.loads((args.results / "metrics.json").read_text())
    closure = json.loads((args.predictions.parent / "complete.json").read_text())
    prediction_audit = json.loads(args.prediction_audit.read_text())
    checks: list[str] = []

    def check(condition: bool, name: str) -> None:
        if not condition:
            raise ValueError(f"evaluation audit failed: {name}")
        checks.append(name)

    check(closure["status"] == "PREDICTIONS_CLOSED_BEFORE_EVALUATION", "closed predictions")
    check(closure["labels_read"] is False, "prediction labels unread")
    check(
        prediction_audit["status"] == "FS_TEST_PREDICTION_CLOSURE_AUDIT_PASS",
        "prediction closure audit",
    )
    check(prediction_audit["predictions_sha256"] == sha256(args.predictions), "prediction SHA")
    check(report["predictions_sha256"] == sha256(args.predictions), "report prediction SHA")
    check(report["prediction_audit_sha256"] == sha256(args.prediction_audit), "report audit SHA")
    with np.load(args.predictions, allow_pickle=False) as saved:
        ids = saved["object_id"].astype(np.int64)
        raw = saved["raw_probabilities"].astype(np.float64)
        calibrated = saved["probabilities"].astype(np.float64)
    reference = pd.read_parquet(args.cohort_dir / "test.parquet")
    check(np.array_equal(ids, reference.object_id), "test IDs")
    labels = reference.target.to_numpy(np.int64)
    components = reference.component.to_numpy(np.int64)
    groups = {
        "pooled": np.ones(len(reference), dtype=bool),
        "F": reference.field.eq("F").to_numpy(),
        "S": reference.field.eq("S").to_numpy(),
    }
    for source in sorted(reference.source.unique()):
        groups[f"source:{source}"] = reference.source.eq(source).to_numpy()
    actual_metrics = {
        name: {
            "calibrated": metrics(calibrated[selected], labels[selected]),
            "raw": metrics(raw[selected], labels[selected]),
        }
        for name, selected in groups.items()
        if selected.any()
    }
    compare(report["metrics"], actual_metrics, "metrics", checks)
    mean_field = float(
        np.mean(
            [
                actual_metrics["F"]["calibrated"]["balanced_accuracy"],
                actual_metrics["S"]["calibrated"]["balanced_accuracy"],
            ]
        )
    )
    compare(report["mean_field_balanced_accuracy"], mean_field, "mean_field_BA", checks)
    actual_bootstrap = bootstrap(
        calibrated,
        raw,
        labels,
        components,
        draws=report["paired_calibrated_minus_raw"]["draws"],
        seed=report["paired_calibrated_minus_raw"]["seed"],
    )
    compare(report["paired_calibrated_minus_raw"], actual_bootstrap, "bootstrap", checks)
    compare(report["reliability"], reliability(calibrated, labels), "reliability", checks)
    check(report["test_target_read"] is True, "target read only at evaluation")
    check(report["model_selection_performed"] is False, "no test model selection")
    check(report["threshold_selection_performed"] is False, "no test threshold selection")
    check(report["N_files_read"] is False, "no N files")
    complete = json.loads((args.results / "complete.json").read_text())
    check(complete["metrics.json"] == sha256(args.results / "metrics.json"), "metrics output SHA")
    result = {
        "status": "FS_TEST_EVALUATION_INDEPENDENT_AUDIT_PASS",
        "checks": len(checks),
        "objects": len(reference),
        "producer_evaluation_module_imported": False,
        "producer_metric_module_imported": False,
        "model_selection_performed": False,
        "N_files_read": False,
        "N_rows_read": False,
        "source_sha256": sha256(Path(__file__)),
    }
    (args.out / "audit.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
