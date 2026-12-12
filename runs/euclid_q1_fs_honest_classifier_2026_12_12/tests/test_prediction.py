from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.prediction import (  # noqa: E402
    build_matrix,
    load_test_identifiers,
    validate_closure_documents,
)


class PredictionTest(unittest.TestCase):
    def test_test_identifier_loader_does_not_return_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(
                {"object_id": [5, 6], "role": ["test", "test"], "target": [0, 2]}
            ).to_parquet(root / "test.parquet", index=False)
            ids, roles = load_test_identifiers(root)
            self.assertEqual(ids.tolist(), [5, 6])
            self.assertEqual(roles.tolist(), ["test", "test"])

    def test_build_matrix_uses_fused_order_and_id_alignment(self) -> None:
        bundle_ids = np.array([6, 5])
        pixel = np.array([[60, 61], [50, 51]], dtype=np.float32)
        pfinal = np.array([[600, 601], [500, 501]], dtype=np.float32)
        result = build_matrix(bundle_ids, pixel, pfinal, np.array([5]), "fused")
        np.testing.assert_array_equal(result, [[50, 51, 500, 501]])
        with self.assertRaisesRegex(ValueError, "kind"):
            build_matrix(bundle_ids, pixel, pfinal, np.array([5]), "unknown")

    def test_evaluation_requires_matching_closed_prediction_audit(self) -> None:
        closure = {
            "status": "PREDICTIONS_CLOSED_BEFORE_EVALUATION",
            "labels_read": False,
            "model_sha256": "m",
            "calibrator_sha256": "c",
            "predictions_sha256": "p",
        }
        audit = {
            "status": "FS_TEST_PREDICTION_CLOSURE_AUDIT_PASS",
            "predictions_sha256": "p",
        }
        freeze = {"model_sha256": "m", "calibrator_sha256": "c"}
        validate_closure_documents(closure, audit, freeze)
        with self.assertRaisesRegex(ValueError, "closure"):
            validate_closure_documents(closure, {**audit, "predictions_sha256": "bad"}, freeze)


if __name__ == "__main__":
    unittest.main()
