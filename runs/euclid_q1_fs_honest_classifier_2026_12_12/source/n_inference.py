from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load_n_identifiers(reference_path: Path) -> np.ndarray:
    frame = pq.read_table(
        reference_path, columns=["object_id", "image_available"]
    ).to_pandas()
    if frame.object_id.duplicated().any():
        raise ValueError("duplicate N object_id")
    if frame.empty or not frame.image_available.to_numpy(bool).all():
        raise ValueError("N reference requires available images")
    return frame.object_id.to_numpy(np.int64)


def validate_n_feature_block(pixel: np.ndarray, pfinal: np.ndarray, objects: int) -> None:
    if pixel.shape != (objects, 84) or pfinal.shape != (objects, 514):
        raise ValueError("N feature shape mismatch")
    if np.isinf(pixel).any() or not np.isfinite(pfinal).all():
        raise ValueError("infinite or invalid N feature values")


def validate_n_freeze(freeze: dict[str, object], test_audit: dict[str, object]) -> None:
    if (
        freeze.get("status") != "FS_MODEL_CALIBRATOR_FROZEN_BEFORE_TEST_AND_N"
        or test_audit.get("status") != "FS_TEST_EVALUATION_INDEPENDENT_AUDIT_PASS"
    ):
        raise ValueError("N inference requires frozen model and passed F/S test audit")


def validate_n_evaluation_gate(
    closure: dict[str, object], audit: dict[str, object], freeze: dict[str, object]
) -> None:
    valid = (
        closure.get("status") == "N_PREDICTIONS_CLOSED_BEFORE_EVALUATION"
        and closure.get("labels_read") is False
        and audit.get("status") == "N_PREDICTION_CLOSURE_AUDIT_PASS"
        and closure.get("predictions_sha256") == audit.get("predictions_sha256")
        and closure.get("model_sha256") == freeze.get("model_sha256")
        and closure.get("calibrator_sha256") == freeze.get("calibrator_sha256")
    )
    if not valid:
        raise ValueError("N evaluation requires matching closed predictions and frozen model")
