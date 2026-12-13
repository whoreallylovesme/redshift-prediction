from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import sklearn
from numpy.typing import NDArray
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier

from lib.models.artifact_registry import load_pickle, model_file, read_release_manifest

CLASS_NAMES = ("STAR", "GALAXY", "QSO")
PIXEL_DIM = 84
PFINAL_DIM = 514
FEATURE_DIM = PIXEL_DIM + PFINAL_DIM
MODEL_ID = "euclid_q1/fs_honest_classifier"
RELEASE = "v1"


def apply_calibration(
    probabilities: NDArray[np.float64], parameters: NDArray[np.float64]
) -> NDArray[np.float64]:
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
        raise ValueError("Invalid calibration input")
    logits = np.log(np.clip(probabilities, 1e-8, 1.0))
    logits = logits / np.exp(parameters[0]) + np.array(
        [parameters[1], 0.0, parameters[2]]
    )[None, :]
    result: NDArray[np.float64] = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    normalized: NDArray[np.float64] = result / result.sum(axis=1, keepdims=True)
    return normalized


@dataclass(frozen=True)
class PredictionBatch:
    raw_probabilities: NDArray[np.float64]
    probabilities: NDArray[np.float64]
    prediction: NDArray[np.int64]
    class_names: NDArray[np.str_]


@dataclass(frozen=True)
class EuclidObjectClassifier:
    model: HistGradientBoostingClassifier
    parameters: NDArray[np.float64]
    model_id: str = MODEL_ID
    release: str = RELEASE

    @classmethod
    def load_frozen(
        cls, model_id: str = MODEL_ID, release: str = RELEASE
    ) -> EuclidObjectClassifier:
        manifest = read_release_manifest(model_id, release)
        expected_sklearn = str(manifest.environment.get("scikit-learn", ""))
        if expected_sklearn and sklearn.__version__ != expected_sklearn:
            raise ValueError(
                f"scikit-learn {expected_sklearn} is required by {model_id}/{release}; "
                f"current version is {sklearn.__version__}"
            )
        model = load_pickle(
            model_id, release, expected_type=HistGradientBoostingClassifier
        )
        with model_file(model_id, release, "calibrator") as path:
            parameters = np.asarray(json.loads(path.read_text())["parameters"], dtype=np.float64)
        if model.n_features_in_ != FEATURE_DIM or not np.array_equal(
            model.classes_, np.arange(3)
        ):
            raise ValueError("Frozen model feature or class schema mismatch")
        if parameters.shape != (3,) or not np.isfinite(parameters).all():
            raise ValueError("Invalid frozen calibrator")
        return cls(model=model, parameters=parameters, model_id=model_id, release=release)

    def predict(
        self, pixel84: NDArray[np.float32], pfinal514: NDArray[np.float32]
    ) -> PredictionBatch:
        pixel84 = np.asarray(pixel84, dtype=np.float32)
        pfinal514 = np.asarray(pfinal514, dtype=np.float32)
        if pixel84.ndim != 2 or pixel84.shape[1] != PIXEL_DIM:
            raise ValueError("pixel84 must have shape Nx84")
        if pfinal514.ndim != 2 or pfinal514.shape[1] != PFINAL_DIM:
            raise ValueError("pfinal514 must have shape Nx514")
        if len(pixel84) != len(pfinal514) or not len(pixel84):
            raise ValueError("Nonempty aligned feature matrices required")
        if np.isinf(pixel84).any() or not np.isfinite(pfinal514).all():
            raise ValueError("Features must be finite; only pixel84 NaN is accepted")
        matrix = np.concatenate([pixel84, pfinal514], axis=1).astype(np.float32)
        raw = np.asarray(self.model.predict_proba(matrix), dtype=np.float64)
        probabilities = apply_calibration(raw, self.parameters)
        prediction = probabilities.argmax(axis=1).astype(np.int64)
        return PredictionBatch(
            raw_probabilities=raw,
            probabilities=probabilities,
            prediction=prediction,
            class_names=np.asarray([CLASS_NAMES[index] for index in prediction]),
        )
