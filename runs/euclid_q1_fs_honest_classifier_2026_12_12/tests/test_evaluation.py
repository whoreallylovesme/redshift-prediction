from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.evaluation import paired_bootstrap, reliability_bins  # noqa: E402


class EvaluationTest(unittest.TestCase):
    def test_paired_bootstrap_handles_components_missing_a_class(self) -> None:
        probabilities = np.array(
            [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.6, 0.2, 0.2],
             [0.1, 0.8, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]]
        )
        labels = np.array([0, 0, 0, 1, 1, 2])
        components = np.array([0, 0, 0, 1, 1, 2])
        result = paired_bootstrap(
            probabilities,
            probabilities * np.array([0.9, 1.0, 1.0]),
            labels,
            components,
            draws=30,
            seed=7,
        )
        self.assertTrue(np.isfinite(result["accuracy"]["difference"]))
        self.assertTrue(np.isfinite(result["balanced_accuracy"]["difference_ci95"]).all())
        self.assertEqual(result["draws"], 30)

    def test_reliability_bins_preserve_class_counts(self) -> None:
        probabilities = np.array([[0.8, 0.1, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])
        labels = np.array([0, 1, 2])
        result = reliability_bins(probabilities, labels, bins=10)
        for name in ("STAR", "GALAXY", "QSO"):
            self.assertEqual(result[name]["class"], name)
            self.assertEqual(sum(row["n"] for row in result[name]["bins"]), 3)
            self.assertEqual(result[name]["bins"][0]["lower"], 0.0)
            self.assertEqual(result[name]["bins"][-1]["upper"], 1.0)


if __name__ == "__main__":
    unittest.main()
