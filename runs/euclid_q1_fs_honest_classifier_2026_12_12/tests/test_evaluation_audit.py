from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.audit_evaluation import bootstrap  # noqa: E402
from source.evaluation import paired_bootstrap  # noqa: E402


class EvaluationAuditTest(unittest.TestCase):
    def test_independent_bootstrap_reproduces_simple_result(self) -> None:
        probabilities = np.array(
            [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.2, 0.2],
             [0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]]
        )
        labels = np.array([0, 0, 0, 1, 1, 2])
        components = np.array([0, 0, 0, 1, 1, 2])
        raw = probabilities * np.array([0.9, 1.0, 1.0])
        actual = bootstrap(probabilities, raw, labels, components, draws=30, seed=7)
        expected = paired_bootstrap(
            probabilities, raw, labels, components, draws=30, seed=7
        )
        self.assertEqual(actual["draws"], 30)
        for key in ("accuracy", "balanced_accuracy", "brier", "nll"):
            self.assertAlmostEqual(actual[key]["difference"], expected[key]["difference"])
            np.testing.assert_allclose(
                actual[key]["difference_ci95"], expected[key]["difference_ci95"]
            )


if __name__ == "__main__":
    unittest.main()
