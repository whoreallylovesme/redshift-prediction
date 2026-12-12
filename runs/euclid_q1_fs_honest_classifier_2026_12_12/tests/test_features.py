from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.features import align_feature_rows, load_cohort_identifiers  # noqa: E402


class FeatureTest(unittest.TestCase):
    def test_align_feature_rows_uses_ids_and_explicit_cache_rows(self) -> None:
        source_ids = np.array([30, 10, 20], dtype=np.int64)
        values = np.array([[3, 30], [1, 10], [2, 20]], dtype=np.float32)
        result = align_feature_rows(
            np.array([20, 30]),
            source_ids,
            values,
            source_rows=np.array([2, 0, 1]),
            name="synthetic",
        )
        np.testing.assert_array_equal(result, np.array([[1, 10], [2, 20]]))

    def test_align_feature_rows_rejects_missing_and_duplicate_ids(self) -> None:
        values = np.ones((2, 3), dtype=np.float32)
        with self.assertRaisesRegex(KeyError, "coverage"):
            align_feature_rows(np.array([99]), np.array([1, 2]), values)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            align_feature_rows(np.array([1]), np.array([1, 1]), values)

    def test_align_feature_rows_allows_nan_but_rejects_inf(self) -> None:
        with self.assertRaisesRegex(ValueError, "infinite"):
            align_feature_rows(
                np.array([1]),
                np.array([1]),
                np.array([[1.0, np.inf]], dtype=np.float32),
            )
        result = align_feature_rows(
            np.array([1]),
            np.array([1]),
            np.array([[1.0, np.nan]], dtype=np.float32),
        )
        self.assertTrue(np.isnan(result[0, 1]))

    def test_load_cohort_identifiers_reads_only_ids_and_roles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expected = []
            for role in ("train", "validation", "calibration", "test"):
                frame = pd.DataFrame(
                    {"object_id": [len(expected) + 1], "role": [role], "target": [2]}
                )
                frame.to_parquet(root / f"{role}.parquet", index=False)
                expected.append((len(expected) + 1, role))
            ids, roles = load_cohort_identifiers(root)
            self.assertEqual(ids.tolist(), [item[0] for item in expected])
            self.assertEqual(roles.tolist(), [item[1] for item in expected])


if __name__ == "__main__":
    unittest.main()
