from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from source.features import align_feature_rows


def load_test_identifiers(cohort_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pq.read_table(cohort_dir / "test.parquet", columns=["object_id", "role"]).to_pandas()
    if frame.empty or not frame.role.eq("test").all() or frame.object_id.duplicated().any():
        raise ValueError("invalid test identifiers")
    return frame.object_id.to_numpy(np.int64), frame.role.to_numpy(str)


def build_matrix(
    bundle_ids: np.ndarray,
    pixel: np.ndarray,
    pfinal: np.ndarray,
    object_ids: np.ndarray,
    kind: str,
) -> np.ndarray:
    if kind == "pixel":
        return align_feature_rows(object_ids, bundle_ids, pixel, name="pixel84").astype(np.float32)
    if kind == "pfinal":
        return align_feature_rows(object_ids, bundle_ids, pfinal, name="pfinal514").astype(
            np.float32
        )
    if kind != "fused":
        raise ValueError(f"unknown feature kind {kind}")
    return np.concatenate(
        [
            align_feature_rows(object_ids, bundle_ids, pixel, name="pixel84"),
            align_feature_rows(object_ids, bundle_ids, pfinal, name="pfinal514"),
        ],
        axis=1,
    ).astype(np.float32)


def validate_closure_documents(
    closure: dict[str, object], audit: dict[str, object], freeze: dict[str, object]
) -> None:
    valid = (
        closure.get("status") == "PREDICTIONS_CLOSED_BEFORE_EVALUATION"
        and closure.get("labels_read") is False
        and audit.get("status") == "FS_TEST_PREDICTION_CLOSURE_AUDIT_PASS"
        and audit.get("predictions_sha256") == closure.get("predictions_sha256")
        and closure.get("model_sha256") == freeze.get("model_sha256")
        and closure.get("calibrator_sha256") == freeze.get("calibrator_sha256")
    )
    if not valid:
        raise ValueError("prediction closure, audit and frozen model do not match")
