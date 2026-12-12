from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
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

EXPECTED = {
    f"{kind}_w{exponent:g}"
    for kind in ("pixel", "pfinal", "fused")
    for exponent in (0.0, 0.5, 1.0)
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def id_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.int64).tobytes()).hexdigest()


def choose_candidate(records: dict[str, dict[str, object]]) -> str:
    return min(
        sorted(records),
        key=lambda name: (
            -float(records[name]["mean_field_balanced_accuracy"]),
            float(records[name]["nll"]),
            name,
        ),
    )


def calibrate(raw: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    logits = np.log(np.clip(raw.astype(np.float64), 1e-8, 1.0))
    logits = logits / np.exp(parameters[0]) + np.array(
        [parameters[1], 0.0, parameters[2]]
    )[None, :]
    result = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return result / result.sum(axis=1, keepdims=True)


def metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    probabilities = probabilities.astype(np.float64)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    labels = np.asarray(labels, dtype=np.int64)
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
    return {
        "n": len(labels),
        "accuracy": float(accuracy_score(labels, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
        "brier": float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1))),
        "nll": -float(
            np.mean(np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-15)))
        ),
        "confusion": matrix.tolist(),
        "per_class": per_class,
    }


def compare(expected: object, actual: object, path: str, checks: list[str]) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            raise ValueError(f"dictionary mismatch at {path}")
        for key in expected:
            compare(expected[key], actual[key], f"{path}.{key}", checks)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"list mismatch at {path}")
        for index, value in enumerate(expected):
            compare(value, actual[index], f"{path}[{index}]", checks)
    elif isinstance(expected, float):
        if not np.isclose(expected, actual, rtol=1e-6, atol=1e-7):
            raise ValueError(f"numeric mismatch at {path}: {expected} != {actual}")
        checks.append(path)
    else:
        if expected != actual:
            raise ValueError(f"value mismatch at {path}: {expected} != {actual}")
        checks.append(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = json.loads((args.training_dir / "complete.json").read_text())
    selection = json.loads((args.training_dir / "selection.json").read_text())
    checks: list[str] = []

    def check(condition: bool, name: str) -> None:
        if not condition:
            raise ValueError(f"training audit failed: {name}")
        checks.append(name)

    check(set(report["candidates"]) == EXPECTED, "exact nine grid cells")
    frames = {
        role: pd.read_parquet(
            args.cohort_dir / f"{role}.parquet",
            columns=["object_id", "target", "field"],
        )
        for role in ("validation", "calibration")
    }
    actual_validation = {}
    for name in sorted(EXPECTED):
        candidate_dir = args.training_dir / name
        record = json.loads((candidate_dir / "record.json").read_text())
        compare(record, report["candidates"][name], f"complete.{name}", checks)
        check(record["model_sha256"] == sha256(candidate_dir / "model.pkl"), f"{name}.model_sha")
        calibrator_document = json.loads((candidate_dir / "calibrator.json").read_text())
        check(
            record["calibrator_sha256"] == sha256(candidate_dir / "calibrator.json"),
            f"{name}.calibrator_sha",
        )
        parameters = np.asarray(calibrator_document["parameters"], dtype=np.float64)
        check(parameters.shape == (3,), f"{name}.parameter_shape")
        check(0.25 <= np.exp(parameters[0]) <= 4.0, f"{name}.temperature_bounds")
        check(np.all(np.abs(parameters[1:]) <= 4.0), f"{name}.bias_bounds")
        compare(
            record["calibration"]["parameters"],
            parameters.tolist(),
            f"{name}.parameters",
            checks,
        )
        for role in ("validation", "calibration"):
            path = candidate_dir / f"{role}_predictions.npz"
            with np.load(path, allow_pickle=False) as saved:
                ids = saved["object_id"].astype(np.int64)
                raw = saved["raw_probabilities"].astype(np.float64)
                stored = saved["probabilities"].astype(np.float64)
            check(np.array_equal(ids, frames[role].object_id), f"{name}.{role}.ids")
            check(record[f"{role}_predictions_sha256"] == sha256(path), f"{name}.{role}.sha")
            recalculated = calibrate(raw, parameters)
            check(
                np.allclose(recalculated, stored, rtol=1e-6, atol=1e-7),
                f"{name}.{role}.recalibration",
            )
            labels = frames[role].target.to_numpy(np.int64)
            actual = metrics(stored, labels)
            if role == "validation":
                fields = frames[role].field.to_numpy(str)
                by_field = {
                    field: metrics(stored[fields == field], labels[fields == field])
                    for field in ("F", "S")
                }
                actual["mean_field_balanced_accuracy"] = float(
                    np.mean([value["balanced_accuracy"] for value in by_field.values()])
                )
                actual["by_field"] = by_field
                compare(record[role], actual, f"{name}.{role}", checks)
                actual_validation[name] = actual
            else:
                compare(record[role]["metrics"], actual, f"{name}.{role}.metrics", checks)
        for role, frame in frames.items():
            expected_hash = id_sha256(frame.object_id.to_numpy(np.int64))
            check(report["role_ids_sha256"][role] == expected_hash, f"receipt.{role}.id_sha")
    selected = choose_candidate(actual_validation)
    check(selection["selected"] == selected, "independent selected candidate")
    check(report["selected"] == selected, "complete selected candidate")
    compare(
        selection["candidates"],
        {name: record["validation"] for name, record in report["candidates"].items()},
        "selection.candidates",
        checks,
    )
    check(
        selection["selected_model_sha256"] == report["candidates"][selected]["model_sha256"],
        "selection model SHA",
    )
    check(
        selection["selected_calibrator_sha256"]
        == report["candidates"][selected]["calibrator_sha256"],
        "selection calibrator SHA",
    )
    check(
        report["outputs"]["selection.json"] == sha256(args.training_dir / "selection.json"),
        "selection SHA",
    )
    check(report["test_target_read"] is False, "no test target")
    check(report["N_files_read"] is False, "no N files")
    check(selection["N_rows_read"] is False, "selection no N rows")
    result = {
        "status": "FS_TRAIN_SELECTION_INDEPENDENT_AUDIT_PASS",
        "selected": selected,
        "candidates": len(EXPECTED),
        "checks": len(checks),
        "producer_training_module_imported": False,
        "test_target_read": False,
        "N_files_read": False,
        "N_rows_read": False,
        "source_sha256": sha256(Path(__file__)),
    }
    (args.out / "audit.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
