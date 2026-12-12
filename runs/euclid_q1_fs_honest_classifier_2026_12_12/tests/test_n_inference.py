from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.n_inference import (  # noqa: E402
    load_n_identifiers,
    validate_n_feature_block,
    validate_n_freeze,
)
from source.n_runtime import Raw14Store, runtime_code_root  # noqa: E402
from source.pixel_features import image_features  # noqa: E402


class NInferenceTest(unittest.TestCase):
    def test_reference_loader_returns_only_available_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.parquet"
            pd.DataFrame(
                {
                    "object_id": [4, 5],
                    "image_available": [True, True],
                    "target": [0, 2],
                    "phz_qso_prob": [0.1, 0.9],
                }
            ).to_parquet(path, index=False)
            ids = load_n_identifiers(path)
            self.assertEqual(ids.tolist(), [4, 5])
            pd.DataFrame({"object_id": [6], "image_available": [False]}).to_parquet(path)
            with self.assertRaisesRegex(ValueError, "available"):
                load_n_identifiers(path)

    def test_feature_block_requires_84_and_514_columns_without_inf(self) -> None:
        pixel = np.full((2, 84), np.nan, dtype=np.float32)
        pfinal = np.ones((2, 514), dtype=np.float32)
        validate_n_feature_block(pixel, pfinal, 2)
        pfinal[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "infinite"):
            validate_n_feature_block(pixel, pfinal, 2)

    def test_n_inference_requires_frozen_model_and_passed_test_audit(self) -> None:
        freeze = {"status": "FS_MODEL_CALIBRATOR_FROZEN_BEFORE_TEST_AND_N"}
        audit = {"status": "FS_TEST_EVALUATION_INDEPENDENT_AUDIT_PASS"}
        validate_n_freeze(freeze, audit)
        with self.assertRaisesRegex(ValueError, "N inference"):
            validate_n_freeze(freeze, {"status": "OTHER"})

    def test_pixel_features_have_84_finite_columns_for_valid_measurements(self) -> None:
        images = np.zeros((2, 12, 64, 64), dtype=np.float32)
        images[:, :4, 28:36, 28:36] = 0.5
        images[:, 4:8] = 0.2
        images[:, 8:12] = 1.0
        normalizer = {
            "scale_ujy": np.ones(4),
            "mean": np.zeros(8),
            "std": np.ones(8),
        }
        features, names = image_features(images, normalizer)
        self.assertEqual(features.shape, (2, 84))
        self.assertEqual(len(names), 84)
        self.assertTrue(np.isfinite(features).all())

    def test_raw14_store_rejects_mismatched_band_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw14.npz"
            np.savez(
                path,
                object_id=np.array([1]),
                flux_ujy=np.ones((1, 14)),
                fluxerr_ujy=np.ones((1, 14)),
                valid_measurement=np.ones((1, 14), dtype=bool),
                bands=np.array(["H"] + ["unused"] * 13),
            )
            with self.assertRaisesRegex(ValueError, "band order"):
                Raw14Store(path)

    def test_raw14_store_allows_bandless_archive_with_pinned_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw14.npz"
            np.savez(
                path,
                object_id=np.array([1]),
                flux_ujy=np.ones((1, 14)),
                fluxerr_ujy=np.ones((1, 14)),
                valid_measurement=np.ones((1, 14), dtype=bool),
            )
            store = Raw14Store(path)
            self.assertEqual(store.flux.shape, (1, 14))

    def test_runtime_code_root_uses_packaged_vendor(self) -> None:
        expected = ROOT / "vendor" / "euclid_q1_clip_v2_2026_11" / "code"
        self.assertEqual(runtime_code_root(), expected)
        self.assertTrue(expected.is_dir())


if __name__ == "__main__":
    unittest.main()
