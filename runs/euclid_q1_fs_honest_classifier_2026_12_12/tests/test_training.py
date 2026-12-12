from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.training import (  # noqa: E402
    apply_calibration,
    class_weights,
    fit_calibrator,
    load_labeled_role,
    mean_field_balanced_accuracy,
    select_candidate,
)


class TrainingTest(unittest.TestCase):
    def test_class_weights_use_train_counts_and_exponent(self) -> None:
        labels = np.array([0, 0, 0, 1, 1, 2])
        np.testing.assert_allclose(class_weights(labels, 0.0), np.ones(3))
        np.testing.assert_allclose(class_weights(labels, 1.0), [2 / 3, 1, 2])
        np.testing.assert_allclose(class_weights(labels, 0.5), np.sqrt([2 / 3, 1, 2]))

    def test_calibration_is_normalized_and_identity_at_zero_parameters(self) -> None:
        probabilities = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
        result = apply_calibration(probabilities, np.zeros(3))
        np.testing.assert_allclose(result, probabilities, atol=1e-12)
        np.testing.assert_allclose(result.sum(axis=1), 1.0)

    def test_fit_calibrator_respects_bounds_and_handles_zero_probabilities(self) -> None:
        probabilities = np.array(
            [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.7, 0.1],
             [0.1, 0.2, 0.7], [0.0, 0.1, 0.9]]
        )
        labels = np.array([0, 0, 1, 1, 2, 2])
        parameters = fit_calibrator(probabilities, labels)
        self.assertEqual(parameters.shape, (3,))
        self.assertGreaterEqual(np.exp(parameters[0]), 0.25)
        self.assertLessEqual(np.exp(parameters[0]), 4.0)
        self.assertTrue(np.all(np.abs(parameters[1:]) <= 4.0))
        calibrated = apply_calibration(probabilities, parameters)
        self.assertTrue(np.isfinite(calibrated).all())
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)

    def test_mean_field_balanced_accuracy_is_not_pooled_ba(self) -> None:
        probabilities = np.array(
            [[0.9, 0.1, 0.0], [0.9, 0.1, 0.0], [0.9, 0.1, 0.0],
             [0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]]
        )
        labels = np.array([0, 0, 0, 1, 1, 2])
        fields = np.array(["F", "F", "F", "F", "S", "S"])
        expected = np.mean(
            [
                balanced_accuracy_score(labels[fields == "F"], labels[fields == "F"]),
                balanced_accuracy_score(labels[fields == "S"], labels[fields == "S"]),
            ]
        )
        actual = mean_field_balanced_accuracy(probabilities, labels, fields)
        self.assertAlmostEqual(actual, expected)

    def test_selection_uses_mean_field_ba_then_nll_then_name(self) -> None:
        records = {
            "b": {"mean_field_balanced_accuracy": 0.8, "nll": 0.4},
            "a": {"mean_field_balanced_accuracy": 0.8, "nll": 0.4},
            "c": {"mean_field_balanced_accuracy": 0.8, "nll": 0.5},
            "d": {"mean_field_balanced_accuracy": 0.7, "nll": 0.1},
        }
        self.assertEqual(select_candidate(records), "a")

    def test_training_role_loader_rejects_test_and_reads_only_allowed_role(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frame = pd.DataFrame(
                {
                    "object_id": [1],
                    "target": [2],
                    "field": ["F"],
                    "component": [3],
                    "source": ["SDSS"],
                    "role": ["validation"],
                }
            )
            frame.to_parquet(root / "validation.parquet", index=False)
            loaded = load_labeled_role(root, "validation")
            self.assertEqual(loaded.object_id.tolist(), [1])
            with self.assertRaisesRegex(ValueError, "role"):
                load_labeled_role(root, "test")


if __name__ == "__main__":
    unittest.main()
