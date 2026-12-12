from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.baselines import bit_metrics, normalize_probabilities  # noqa: E402
from source.n_inference import validate_n_evaluation_gate  # noqa: E402


class BaselineTest(unittest.TestCase):
    def test_probability_normalization_and_validity(self) -> None:
        probabilities, valid = normalize_probabilities(
            np.array([[1.0, 1.0, 2.0], [np.nan, 1.0, 0.0], [-1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
        )
        self.assertEqual(valid.tolist(), [True, False, False, False])
        np.testing.assert_allclose(probabilities[0], [0.25, 0.25, 0.5])
        self.assertTrue((probabilities[~valid] == 0).all())

    def test_official_bit_metrics_keep_multiclass_separate(self) -> None:
        result = bit_metrics(
            np.array([1.0, 2.0, 3.0, np.nan]), np.array([0, 1, 2, 2])
        )
        self.assertEqual(result["n_with_valid_bits"], 3)
        self.assertEqual(result["multi_class"], 1)
        self.assertEqual(result["no_class"], 0)
        self.assertEqual(result["per_class"][0]["precision"], 0.5)
        self.assertEqual(result["per_class"][2]["recall"], 0.0)

    def test_n_evaluation_requires_closed_prediction_and_matching_freeze(self) -> None:
        closure = {
            "status": "N_PREDICTIONS_CLOSED_BEFORE_EVALUATION",
            "labels_read": False,
            "predictions_sha256": "p",
            "model_sha256": "m",
            "calibrator_sha256": "c",
        }
        audit = {"status": "N_PREDICTION_CLOSURE_AUDIT_PASS", "predictions_sha256": "p"}
        freeze = {"model_sha256": "m", "calibrator_sha256": "c"}
        validate_n_evaluation_gate(closure, audit, freeze)
        with self.assertRaisesRegex(ValueError, "N evaluation"):
            validate_n_evaluation_gate(closure, audit, {**freeze, "model_sha256": "bad"})


if __name__ == "__main__":
    unittest.main()
