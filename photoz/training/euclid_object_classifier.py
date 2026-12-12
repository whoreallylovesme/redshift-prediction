from __future__ import annotations

import json
import pickle
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier

from lib.metrics.classification import balanced_accuracy, classification_metrics
from lib.utils.artifacts import sha256_file, write_artifact_manifest
from lib.utils.utils import load_yaml_as
from lib.workflow.data import code_version
from photoz.data.euclid_object_classifier import FeatureBundle, read_feature_bundle
from photoz.models.euclid_object_classifier import apply_calibration

KINDS: tuple[Literal["pixel", "pfinal", "fused"], ...] = ("pixel", "pfinal", "fused")
EXPONENTS = (0.0, 0.5, 1.0)
ROLES = ("train", "validation", "calibration")
DEFAULT_KINDS: list[Literal["pixel", "pfinal", "fused"]] = list(KINDS)


class TrainRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cohort_dir: Path
    features: Path
    kinds: list[Literal["pixel", "pfinal", "fused"]] = Field(
        default_factory=lambda: DEFAULT_KINDS.copy()
    )
    class_weight_exponents: list[float] = Field(default_factory=lambda: list(EXPONENTS))
    seed: int = 20261212
    learning_rate: float = Field(default=0.05, gt=0)
    max_iter: int = Field(default=200, gt=0)
    max_leaf_nodes: int = Field(default=15, gt=1)
    min_samples_leaf: int = Field(default=20, gt=0)
    l2_regularization: float = Field(default=1.0, ge=0)


@dataclass(frozen=True)
class TrainingResult:
    selected: str
    predictions: Path


def class_weights(labels: NDArray[np.int64], exponent: float = 1.0) -> NDArray[np.float64]:
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=3)
    if not len(labels) or (counts == 0).any():
        raise ValueError("Class weights require all three nonempty classes")
    if not np.isfinite(exponent) or not 0 <= exponent <= 1:
        raise ValueError("Class-weight exponent must be in [0, 1]")
    return (len(labels) / (3.0 * counts)) ** exponent


def fit_calibrator(
    probabilities: NDArray[np.float64], labels: NDArray[np.int64]
) -> NDArray[np.float64]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.shape != (len(labels), 3) or not len(labels):
        raise ValueError("Calibration requires aligned Nx3 probabilities and labels")
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Invalid calibration labels")

    def objective(parameters: NDArray[np.float64]) -> float:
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
        raise ValueError(f"Calibration optimization failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64)


def select_candidate(records: Mapping[str, Mapping[str, Any]]) -> str:
    if not records:
        raise ValueError("No candidates")
    return min(
        sorted(records),
        key=lambda name: (
            -float(records[name]["mean_field_balanced_accuracy"]),
            float(records[name]["nll"]),
            name,
        ),
    )


def _load_role(cohort_dir: Path, role: str) -> pd.DataFrame:
    if role not in ROLES:
        raise ValueError(f"Training contour cannot read role {role}")
    columns = ["object_id", "target", "field", "component", "source", "role"]
    frame = pq.read_table(cohort_dir / f"{role}.parquet", columns=columns).to_pandas()
    if frame.empty or not frame.role.eq(role).all() or not frame.field.isin(["F", "S"]).all():
        raise ValueError(f"Invalid labeled role {role}")
    if frame.object_id.duplicated().any() or not frame.target.isin([0, 1, 2]).all():
        raise ValueError(f"Invalid IDs or targets in {role}")
    return frame


def _matrix(bundle: FeatureBundle, kind: str) -> NDArray[np.float32]:
    if kind == "pixel":
        return bundle.pixel84
    if kind == "pfinal":
        return bundle.pfinal514
    if kind != "fused":
        raise ValueError(f"Unknown feature kind {kind}")
    return np.concatenate([bundle.pixel84, bundle.pfinal514], axis=1).astype(np.float32)


def _mean_field_ba(
    probabilities: NDArray[np.float64], labels: NDArray[np.int64], fields: NDArray[np.str_]
) -> float:
    prediction = probabilities.argmax(axis=1).astype(np.int64)
    values = []
    for field in ("F", "S"):
        selected = fields == field
        if not selected.any():
            raise ValueError(f"Field {field} is absent")
        values.append(balanced_accuracy(labels[selected], prediction[selected]))
    return float(np.mean(values))


def train(recipe: TrainRecipe, out_dir: Path) -> TrainingResult:
    out_dir.mkdir(parents=True, exist_ok=False)
    frames = {role: _load_role(recipe.cohort_dir, role) for role in ROLES}
    for first_index, first in enumerate(ROLES):
        for second in ROLES[first_index + 1 :]:
            if set(frames[first].object_id) & set(frames[second].object_id):
                raise ValueError("Object overlap between training roles")
            if set(frames[first].component) & set(frames[second].component):
                raise ValueError("Component overlap between training roles")
    bundles = {
        role: read_feature_bundle(
            recipe.features, object_ids=frame.object_id.to_numpy(np.int64)
        )
        for role, frame in frames.items()
    }
    labels = {role: frame.target.to_numpy(np.int64) for role, frame in frames.items()}
    fields = {role: frame.field.to_numpy(str) for role, frame in frames.items()}
    records = {}
    for kind in recipe.kinds:
        matrices = {role: _matrix(bundle, kind) for role, bundle in bundles.items()}
        for exponent in recipe.class_weight_exponents:
            name = f"{kind}_w{exponent:g}"
            candidate_dir = out_dir / name
            candidate_dir.mkdir()
            weights = class_weights(labels["train"], exponent)
            model = HistGradientBoostingClassifier(
                learning_rate=recipe.learning_rate,
                max_iter=recipe.max_iter,
                max_leaf_nodes=recipe.max_leaf_nodes,
                min_samples_leaf=recipe.min_samples_leaf,
                l2_regularization=recipe.l2_regularization,
                early_stopping=False,
                random_state=recipe.seed,
            )
            model.fit(
                matrices["train"], labels["train"], sample_weight=weights[labels["train"]]
            )
            with (candidate_dir / "model.pkl").open("wb") as stream:
                pickle.dump(model, stream)
            raw_calibration = model.predict_proba(matrices["calibration"])
            raw_validation = model.predict_proba(matrices["validation"])
            parameters = fit_calibrator(raw_calibration, labels["calibration"])
            calibrated_calibration = apply_calibration(raw_calibration, parameters)
            calibrated_validation = apply_calibration(raw_validation, parameters)
            calibrator = {
                "parameters": parameters.tolist(),
                "temperature": float(np.exp(parameters[0])),
                "bias_star": float(parameters[1]),
                "bias_qso": float(parameters[2]),
                "bounds": {"temperature": [0.25, 4.0], "bias": [-4.0, 4.0]},
                "regularization": 1e-4,
            }
            (candidate_dir / "calibrator.json").write_text(json.dumps(calibrator, indent=1) + "\n")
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
            validation = classification_metrics(calibrated_validation, labels["validation"])
            validation["mean_field_balanced_accuracy"] = _mean_field_ba(
                calibrated_validation, labels["validation"], fields["validation"]
            )
            validation["by_field"] = {
                field: classification_metrics(
                    calibrated_validation[fields["validation"] == field],
                    labels["validation"][fields["validation"] == field],
                )
                for field in ("F", "S")
            }
            record = {
                "name": name,
                "kind": kind,
                "class_weight_exponent": exponent,
                "train_class_weights": weights.tolist(),
                "train_objects": len(labels["train"]),
                "validation": validation,
                "calibration": {
                    "parameters": parameters.tolist(),
                    "metrics": classification_metrics(
                        calibrated_calibration, labels["calibration"]
                    ),
                },
                "model_sha256": sha256_file(candidate_dir / "model.pkl"),
                "calibrator_sha256": sha256_file(candidate_dir / "calibrator.json"),
            }
            (candidate_dir / "record.json").write_text(json.dumps(record, indent=1) + "\n")
            records[name] = record
    selected = select_candidate({name: record["validation"] for name, record in records.items()})
    selected_dir = out_dir / selected
    shutil.copyfile(selected_dir / "model.pkl", out_dir / "model.pkl")
    shutil.copyfile(selected_dir / "calibrator.json", out_dir / "calibrator.json")
    validation = records[selected]["validation"]
    selection = {
        "status": "FS_VALIDATION_SELECTION_FROZEN",
        "selected": selected,
        "criterion": "maximum mean(F,S) validation balanced accuracy; NLL then name tie-break",
        "selected_model_sha256": records[selected]["model_sha256"],
        "selected_calibrator_sha256": records[selected]["calibrator_sha256"],
        "candidates": {name: record["validation"] for name, record in records.items()},
        "N_files_read": False,
        "test_target_read": False,
    }
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    with np.load(selected_dir / "validation_predictions.npz", allow_pickle=False) as saved:
        raw_selected = saved["raw_probabilities"].astype(np.float64)
    selected_probabilities = apply_calibration(
        raw_selected, np.asarray(records[selected]["calibration"]["parameters"], dtype=np.float64)
    )
    prediction_labels = labels["validation"]
    selected_ids = frames["validation"].object_id.to_numpy(np.int64)
    prediction = selected_probabilities.argmax(axis=1)
    class_names = np.array(("STAR", "GALAXY", "QSO"))[prediction]
    predictions_path = out_dir / "predictions.parquet"
    pd.DataFrame(
        {
            "object_id": selected_ids,
            "y_true": prediction_labels,
            "y_pred": prediction,
            "class_name": class_names,
            "raw_prob_star": raw_selected[:, 0],
            "raw_prob_galaxy": raw_selected[:, 1],
            "raw_prob_qso": raw_selected[:, 2],
            "prob_star": selected_probabilities[:, 0],
            "prob_galaxy": selected_probabilities[:, 1],
            "prob_qso": selected_probabilities[:, 2],
        }
    ).to_parquet(predictions_path, index=False)
    provenance = {
        "model_id": "euclid_q1/fs_honest_classifier_candidate",
        "selected": selected,
        "feature_sha256": sha256_file(recipe.features),
        "cohort_sha256": {
            role: sha256_file(recipe.cohort_dir / f"{role}.parquet") for role in ROLES
        },
        "predictions_sha256": sha256_file(predictions_path),
        "N_files_read": False,
        "test_target_read": False,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")
    report = {
        "status": "FS_GRID_TRAIN_CALIBRATE_SELECT_COMPLETE",
        "selected": selected,
        "candidates": records,
        "N_files_read": False,
        "test_target_read": False,
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=1) + "\n")
    write_artifact_manifest(
        out_dir,
        [
            out_dir / "model.pkl",
            out_dir / "calibrator.json",
            out_dir / "selection.json",
            out_dir / "train_report.json",
            out_dir / "provenance.json",
            predictions_path,
        ],
        method="euclid_object_classifier_training",
        kind="external",
        estimator="photoz.training.euclid_object_classifier:run_method",
        task="object_classification",
        code_sha256=code_version(["photoz.training.euclid_object_classifier"]),
        dataset_sha256=sha256_file(recipe.features),
        features=list(recipe.kinds),
        id_column="object_id",
        target="target",
        config=recipe.model_dump(mode="json"),
    )
    return TrainingResult(selected=selected, predictions=predictions_path)


def run_method(config_path: Path, out_dir: Path) -> Path:
    recipe = load_yaml_as(str(config_path), TrainRecipe)
    return train(recipe, out_dir).predictions
