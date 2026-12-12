from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.prediction import build_matrix, load_test_identifiers  # noqa: E402
from source.training import apply_calibration  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    freeze = json.loads((args.freeze_dir / "freeze.json").read_text())
    if freeze.get("status") != "FS_MODEL_CALIBRATOR_FROZEN_BEFORE_TEST_AND_N":
        raise ValueError("model is not frozen before test")
    model_path = args.freeze_dir / "model.pkl"
    calibrator_path = args.freeze_dir / "calibrator.json"
    if freeze["model_sha256"] != sha256(model_path):
        raise ValueError("frozen model SHA mismatch")
    if freeze["calibrator_sha256"] != sha256(calibrator_path):
        raise ValueError("frozen calibrator SHA mismatch")
    ids, roles = load_test_identifiers(args.cohort_dir)
    with np.load(args.features, allow_pickle=False) as saved:
        matrix = build_matrix(
            saved["object_id"].astype(np.int64),
            saved["pixel84"].astype(np.float32),
            saved["pfinal514"].astype(np.float32),
            ids,
            str(freeze["kind"]),
        )
    with model_path.open("rb") as stream:
        model = pickle.load(stream)
    raw = model.predict_proba(matrix)
    calibrator = json.loads(calibrator_path.read_text())
    parameters = np.asarray(calibrator["parameters"], dtype=np.float64)
    probabilities = apply_calibration(raw, parameters)
    prediction = probabilities.argmax(axis=1)
    np.savez(
        args.out / "predictions.npz",
        object_id=ids,
        raw_probabilities=raw.astype(np.float32),
        probabilities=probabilities.astype(np.float32),
        prediction=prediction.astype(np.int8),
    )
    closure = {
        "status": "PREDICTIONS_CLOSED_BEFORE_EVALUATION",
        "role": roles[0],
        "objects": len(ids),
        "input_columns": ["object_id", "role"],
        "labels_read": False,
        "test_target_read": False,
        "N_files_read": False,
        "N_rows_read": False,
        "model_sha256": sha256(model_path),
        "calibrator_sha256": sha256(calibrator_path),
        "freeze_sha256": sha256(args.freeze_dir / "freeze.json"),
        "features_sha256": sha256(args.features),
        "predictions_sha256": sha256(args.out / "predictions.npz"),
        "source_sha256": {
            "prediction.py": sha256(Path(__file__).with_name("prediction.py")),
            "predict_frozen.py": sha256(Path(__file__)),
        },
    }
    (args.out / "complete.json").write_text(json.dumps(closure, indent=1) + "\n")
    print(json.dumps(closure), flush=True)


if __name__ == "__main__":
    main()
