from __future__ import annotations

from typing import Any, cast
from unittest import TestCase

import numpy as np

from photoz import euclid_eval
from photoz.bootstrap import seed_tile_boot
from photoz.data.euclid_report import EvalBlock, SeedStack


def stack(ids: list[int], rows: list[list[float]]) -> SeedStack:
    z = np.asarray(rows, dtype=float)
    return SeedStack(
        ids=np.asarray(ids, dtype=np.int64), z=z, s=np.full(z.shape, 0.1, dtype=float)
    )


class PairedBaselineTests(TestCase):
    def test_direct_paired_delta_uses_same_ids_and_common_finite_mask(self) -> None:
        self.assertTrue(hasattr(euclid_eval, "paired_baseline"), "paired baseline is missing")
        new = stack([1, 3, 4, 5], [[0.1, 0.3, np.nan, 0.8], [0.1, 0.3, np.nan, 0.8]])
        baseline = stack([1, 3, 4, 5], [[0.2, 0.3, 0.3, 0.4], [0.2, 0.3, 0.3, 0.4]])
        truth = np.array([0.1, np.nan, 0.3, 0.4])
        tiles = np.array([1, 2, 1, 2])
        result = cast(
            dict[str, Any],
            euclid_eval.paired_baseline(new, baseline, truth, tiles, n_boot=9, seed=17),
        )
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["tiles"], 2)
        self.assertAlmostEqual(
            result["d_nmad"], result["new"]["nmad"] - result["baseline"]["nmad"]
        )
        self.assertAlmostEqual(
            result["d_out"], result["new"]["outliers"] - result["baseline"]["outliers"]
        )
        expected_nmad, expected_out = seed_tile_boot(
            new.z[:, [0, 3]], baseline.z[:, [0, 3]], truth[[0, 3]], tiles[[0, 3]], 9, 17
        )
        np.testing.assert_allclose(result["d_nmad_ci95"], expected_nmad)
        np.testing.assert_allclose(result["d_out_ci95"], expected_out)
        reversed_ids = stack([5, 3, 4, 1], baseline.z[:, ::-1].tolist())
        with self.assertRaisesRegex(ValueError, "identical IDs"):
            euclid_eval.paired_baseline(new, reversed_ids, truth, tiles, n_boot=9)

    def test_paired_eval_blocks_keep_selected_rows_and_h6_mask(self) -> None:
        self.assertTrue(
            hasattr(euclid_eval, "paired_baseline_blocks"), "paired eval blocks are missing"
        )
        new = {
            "north": stack([51, 53], [[0.51, 0.53], [0.52, 0.54]]),
            "nb": stack([61], [[0.61], [0.62]]),
            "h6": stack([71, 73], [[0.71, 0.73], [0.72, 0.74]]),
        }
        baseline = {
            "north": stack([51, 53], [[0.50, 0.52], [0.50, 0.52]]),
            "nb": stack([61], [[0.60], [0.60]]),
            "h6": stack([71, 73], [[0.70, 0.70], [0.70, 0.70]]),
        }
        block = EvalBlock(
            name="N_SELECTED", sets=("north", "nb"), rows=np.array([1, 2]),
            z=np.array([0.53, 0.61]), tiles=np.array([53, 61]),
            phz=np.array([0.5, 0.6]),
        )
        result = cast(
            dict[str, Any],
            euclid_eval.paired_baseline_blocks(new, baseline, [block], n_boot=7, seed=23),
        )
        self.assertEqual(result["N_SELECTED"]["n"], 2)
        self.assertAlmostEqual(
            result["N_SELECTED"]["d_nmad"],
            result["N_SELECTED"]["new"]["nmad"] - result["N_SELECTED"]["baseline"]["nmad"],
        )
        h6 = cast(
            dict[str, Any],
            euclid_eval.paired_baseline(
                new["h6"], baseline["h6"], np.array([0.71, 0.73]), np.array([71, 73]),
                mask=np.array([True, False]), n_boot=7, seed=23,
            ),
        )
        self.assertEqual(h6["n"], 1)
        self.assertEqual(h6["tiles"], 1)
        np.testing.assert_allclose(h6["new"]["nmad"], 0.0, atol=1e-12)
        np.testing.assert_allclose(h6["d_out"], 0.0)

    def test_paired_baseline_empty_common_mask_is_explicit(self) -> None:
        self.assertTrue(hasattr(euclid_eval, "paired_baseline"), "paired baseline is missing")
        new = stack([71], [[0.71]])
        baseline = stack([71], [[0.70]])
        result = euclid_eval.paired_baseline(
            new, baseline, np.array([np.nan]), np.array([71]), n_boot=5
        )
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["d_nmad_ci95"], [np.nan, np.nan])
        self.assertEqual(result["d_out_ci95"], [np.nan, np.nan])
