from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.features import align_feature_rows  # noqa: E402
from source.training import (  # noqa: E402
    apply_calibration,
    class_weights,
    classification_metrics,
    fit_calibrator,
    load_labeled_role,
    mean_field_balanced_accuracy,
    select_candidate,
)

KINDS = ("pixel", "pfinal", "fused")
EXPONENTS = (0.0, 0.5, 1.0)
ROLES = ("train", "validation", "calibration")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def id_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.int64).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=False)
    frames = {role: load_labeled_role(args.cohort_dir, role) for role in ROLES}
    with np.load(args.features, allow_pickle=False) as saved:
        feature_ids = saved["object_id"].astype(np.int64)
        pixel = saved["pixel84"].astype(np.float32)
        pfinal = saved["pfinal514"].astype(np.float32)
    matrices: dict[str, dict[str, np.ndarray]] = {}
    for kind in KINDS:
        matrices[kind] = {}
        for role, frame in frames.items():
            ids = frame.object_id.to_numpy(np.int64)
            if kind == "pixel":
                matrix = align_feature_rows(ids, feature_ids, pixel, name="pixel84")
            elif kind == "pfinal":
                matrix = align_feature_rows(ids, feature_ids, pfinal, name="pfinal514")
            else:
                matrix = np.concatenate(
                    [
                        align_feature_rows(ids, feature_ids, pixel, name="pixel84"),
                        align_feature_rows(ids, feature_ids, pfinal, name="pfinal514"),
                    ],
                    axis=1,
                )
            matrices[kind][role] = matrix.astype(np.float32)
    labels = {
        role: frame.target.to_numpy(np.int64) for role, frame in frames.items()
    }
    fields = {role: frame.field.to_numpy(str) for role, frame in frames.items()}
    records = {}
    for kind in KINDS:
        for exponent in EXPONENTS:
            name = f"{kind}_w{exponent:g}"
            candidate_dir = args.out / name
            candidate_dir.mkdir()
            weights_by_class = class_weights(labels["train"], exponent)
            model = HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_iter=200,
                max_leaf_nodes=15,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=20261212,
            )
            model.fit(
                matrices[kind]["train"],
                labels["train"],
                sample_weight=weights_by_class[labels["train"]],
            )
            with (candidate_dir / "model.pkl").open("wb") as stream:
                pickle.dump(model, stream)
            raw_calibration = model.predict_proba(matrices[kind]["calibration"])
            raw_validation = model.predict_proba(matrices[kind]["validation"])
            parameters = fit_calibrator(raw_calibration, labels["calibration"])
            calibrated_calibration = apply_calibration(raw_calibration, parameters)
            calibrated_validation = apply_calibration(raw_validation, parameters)
            (candidate_dir / "calibrator.json").write_text(
                json.dumps(
                    {
                        "parameters": parameters.tolist(),
                        "temperature": float(np.exp(parameters[0])),
                        "bias_star": float(parameters[1]),
                        "bias_qso": float(parameters[2]),
                        "bounds": {"temperature": [0.25, 4.0], "bias": [-4.0, 4.0]},
                        "regularization": 1e-4,
                    },
                    indent=1,
                )
                + "\n"
            )
            np.savez(
                candidate_dir / "calibration_predictions.npz",
                object_id=frames["calibration"].object_id.to_numpy(np.int64),
                raw_probabilities=raw_calibration.astype(np.float32),
                probabilities=calibrated_calibration.astype(np.float32),
            )
            np.savez(
                candidate_dir / "validation_predictions.npz",
                object_id=frames["validation"].object_id.to_numpy(np.int64),
                raw_probabilities=raw_validation.astype(np.float32),
                probabilities=calibrated_validation.astype(np.float32),
            )
            by_field = {
                field: classification_metrics(
                    calibrated_validation[fields["validation"] == field],
                    labels["validation"][fields["validation"] == field],
                )
                for field in ("F", "S")
            }
            validation = classification_metrics(calibrated_validation, labels["validation"])
            validation["mean_field_balanced_accuracy"] = mean_field_balanced_accuracy(
                calibrated_validation, labels["validation"], fields["validation"]
            )
            validation["by_field"] = by_field
            record = {
                "name": name,
                "kind": kind,
                "class_weight_exponent": exponent,
                "train_class_weights": weights_by_class.tolist(),
                "train_objects": len(labels["train"]),
                "validation": validation,
                "calibration": {
                    "parameters": parameters.tolist(),
                    "metrics": classification_metrics(
                        calibrated_calibration, labels["calibration"]
                    ),
                },
                "model_sha256": sha256(candidate_dir / "model.pkl"),
                "calibrator_sha256": sha256(candidate_dir / "calibrator.json"),
                "validation_predictions_sha256": sha256(
                    candidate_dir / "validation_predictions.npz"
                ),
                "calibration_predictions_sha256": sha256(
                    candidate_dir / "calibration_predictions.npz"
                ),
            }
            (candidate_dir / "record.json").write_text(json.dumps(record, indent=1) + "\n")
            records[name] = record
            print(
                json.dumps(
                    {
                        "candidate": name,
                        "mean_field_BA": validation["mean_field_balanced_accuracy"],
                        "validation_BA": validation["balanced_accuracy"],
                        "validation_NLL": validation["nll"],
                    }
                ),
                flush=True,
            )
    selected = select_candidate({name: record["validation"] for name, record in records.items()})
    selection = {
        "status": "FS_VALIDATION_SELECTION_FROZEN",
        "selected": selected,
        "criterion": "maximum mean(F,S) validation balanced accuracy; NLL then name tie-break",
        "selected_model": str(Path(selected) / "model.pkl"),
        "selected_calibrator": str(Path(selected) / "calibrator.json"),
        "selected_model_sha256": records[selected]["model_sha256"],
        "selected_calibrator_sha256": records[selected]["calibrator_sha256"],
        "candidates": {name: record["validation"] for name, record in records.items()},
        "fit_role": "train",
        "calibration_role": "calibration",
        "selection_role": "validation",
        "test_target_read": False,
        "test_predictions_read": False,
        "N_files_read": False,
        "N_rows_read": False,
    }
    (args.out / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    report = {
        "status": "FS_GRID_TRAIN_CALIBRATE_SELECT_COMPLETE",
        "selected": selected,
        "candidates": records,
        "role_ids_sha256": {
            role: id_sha256(frame.object_id.to_numpy(np.int64)) for role, frame in frames.items()
        },
        "inputs": {
            "features": sha256(args.features),
            "cohort": {
                role: sha256(args.cohort_dir / f"{role}.parquet") for role in ROLES
            },
        },
        "outputs": {"selection.json": sha256(args.out / "selection.json")},
        "source_sha256": {
            "training.py": sha256(Path(__file__).with_name("training.py")),
            "features.py": sha256(Path(__file__).with_name("features.py")),
            "train_grid.py": sha256(Path(__file__)),
        },
        "test_target_read": False,
        "N_files_read": False,
        "N_rows_read": False,
        "seconds": time.monotonic() - started,
    }
    (args.out / "complete.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"selected": selected, "seconds": report["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
