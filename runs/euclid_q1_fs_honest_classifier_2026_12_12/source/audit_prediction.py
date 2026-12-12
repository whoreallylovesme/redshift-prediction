from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import logsumexp


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    checks: list[str] = []

    def check(condition: bool, name: str) -> None:
        if not condition:
            raise ValueError(f"prediction closure audit failed: {name}")
        checks.append(name)

    freeze = json.loads((args.freeze_dir / "freeze.json").read_text())
    closure = json.loads((args.predictions.parent / "complete.json").read_text())
    check(closure["status"] == "PREDICTIONS_CLOSED_BEFORE_EVALUATION", "closure status")
    check(closure["labels_read"] is False, "no labels")
    check(closure["input_columns"] == ["object_id", "role"], "target-free input columns")
    check(closure["N_files_read"] is False, "no N files")
    check(closure["predictions_sha256"] == sha256(args.predictions), "prediction SHA")
    model_path = args.freeze_dir / "model.pkl"
    calibrator_path = args.freeze_dir / "calibrator.json"
    check(freeze["model_sha256"] == sha256(model_path), "model SHA")
    check(freeze["calibrator_sha256"] == sha256(calibrator_path), "calibrator SHA")
    frame = pq.read_table(
        args.cohort_dir / "test.parquet", columns=["object_id", "role"]
    ).to_pandas()
    ids = frame.object_id.to_numpy(np.int64)
    check(frame.role.eq("test").all(), "test role IDs")
    with np.load(args.features, allow_pickle=False) as saved:
        bundle_ids = saved["object_id"].astype(np.int64)
        pixel = saved["pixel84"].astype(np.float32)
        pfinal = saved["pfinal514"].astype(np.float32)
    lookup = {int(value): index for index, value in enumerate(bundle_ids)}
    rows = np.array([lookup[int(value)] for value in ids], dtype=np.int64)
    if freeze["kind"] == "pixel":
        matrix = pixel[rows]
    elif freeze["kind"] == "pfinal":
        matrix = pfinal[rows]
    else:
        check(freeze["kind"] == "fused", "feature kind")
        matrix = np.concatenate([pixel[rows], pfinal[rows]], axis=1)
    with model_path.open("rb") as stream:
        model = pickle.load(stream)
    raw = model.predict_proba(matrix)
    parameters = np.asarray(
        json.loads(calibrator_path.read_text())["parameters"], dtype=np.float64
    )
    logits = np.log(np.clip(raw, 1e-8, 1.0)) / np.exp(parameters[0])
    logits += np.array([parameters[1], 0.0, parameters[2]])[None, :]
    calibrated = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    calibrated /= calibrated.sum(axis=1, keepdims=True)
    with np.load(args.predictions, allow_pickle=False) as saved:
        check(
            set(saved.files)
            == {"object_id", "raw_probabilities", "probabilities", "prediction"},
            "prediction schema",
        )
        check(np.array_equal(saved["object_id"], ids), "prediction IDs")
        check(np.allclose(saved["raw_probabilities"], raw, rtol=1e-6, atol=1e-7), "raw forward")
        check(
            np.allclose(saved["probabilities"], calibrated, rtol=1e-6, atol=1e-7),
            "calibrated forward",
        )
        check(
            np.array_equal(saved["prediction"], calibrated.argmax(axis=1)),
            "prediction argmax",
        )
        check(
            np.allclose(saved["probabilities"].sum(axis=1), 1.0, atol=1e-6),
            "probability normalization",
        )
    result = {
        "status": "FS_TEST_PREDICTION_CLOSURE_AUDIT_PASS",
        "checks": len(checks),
        "objects": len(ids),
        "predictions_sha256": sha256(args.predictions),
        "model_sha256": sha256(model_path),
        "calibrator_sha256": sha256(calibrator_path),
        "target_columns_read": [],
        "producer_prediction_module_imported": False,
        "N_files_read": False,
        "N_rows_read": False,
        "source_sha256": sha256(Path(__file__)),
    }
    (args.out / "audit.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
