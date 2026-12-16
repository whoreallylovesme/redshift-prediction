from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from photoz.data.star_selection import SELECTION_SETS, load_star_selection
from photoz.training.star_selection import _resolve_config


class StarSelectionTest(TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.ids = {
            name: np.asarray([10, 30], dtype=np.int64) for name in SELECTION_SETS
        }

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_selection(self, **overrides: np.ndarray) -> Path:
        arrays = dict(self.ids)
        arrays.update(overrides)
        path = self.root / "selection.npz"
        np.savez(path, allow_pickle=False, **arrays)
        return path

    def test_load_and_mask_preserve_selection_and_packet_order(self) -> None:
        path = self.write_selection(f_train=np.asarray([30, 10], dtype=np.int64))
        selection = load_star_selection(path)
        self.assertIsNotNone(selection)
        assert selection is not None
        self.assertEqual(selection.path, path)
        self.assertEqual(len(selection.sha256), 64)
        self.assertEqual(set(selection.ids), set(SELECTION_SETS))
        np.testing.assert_array_equal(selection.ids["f_train"], [30, 10])
        mask = selection.mask("f_train", np.asarray([40, 10, 30, 20], dtype=np.int64))
        np.testing.assert_array_equal(mask, [False, True, True, False])
        self.assertEqual(mask.dtype, np.bool_)
        self.assertIsNone(load_star_selection(None))

    def test_required_keys_dtype_shape_and_unique_ids_are_validated(self) -> None:
        cases: dict[str, dict[str, np.ndarray]] = {
            "missing": {name: value for name, value in self.ids.items() if name != "valid"},
            "dtype": {**self.ids, "valid": np.asarray([10], dtype=np.int32)},
            "shape": {**self.ids, "valid": np.asarray([[10]], dtype=np.int64)},
            "duplicate": {**self.ids, "valid": np.asarray([10, 10], dtype=np.int64)},
        }
        for name, arrays in cases.items():
            with self.subTest(name=name):
                path = self.root / f"{name}.npz"
                np.savez(path, allow_pickle=False, **arrays)
                with self.assertRaises(ValueError):
                    load_star_selection(path)

    def test_mask_rejects_unknown_set_and_selection_outside_packet(self) -> None:
        selection = load_star_selection(self.write_selection())
        assert selection is not None
        with self.assertRaisesRegex(KeyError, "unknown"):
            selection.mask("unknown", np.asarray([10, 30], dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "subset"):
            selection.mask("f_train", np.asarray([10, 20], dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            selection.mask("f_train", np.asarray([[10, 30]], dtype=np.int64))

    def test_materialized_config_paths_resolve_from_working_directory(self) -> None:
        nested = self.root / "runs/recipe/configs"
        nested.mkdir(parents=True)
        config = nested / "selection.yaml"
        config.write_text(
            json.dumps(
                {
                    "model": "euclid_star_selection",
                    "packet": "datasets/euclid_q1/packets/dataset.h5",
                    "cdfs_packet": "datasets/euclid_q1/packets/cdfs.h5",
                    "ho_packet": "datasets/euclid_q1/packets/ho.h5",
                    "eval_sets": [
                        {"name": name, "packet": f"datasets/euclid_q1/packets/{name}.h5"}
                        for name in ("nb", "ho", "d2", "d3", "d4", "d5", "h6")
                    ],
                    "baseline_meta": "runs/baseline/P_final/P_final_20261025.json",
                    "normalizers": "datasets/euclid_q1/packets/normalizers.json",
                    "pfinal_state": "models/euclid_q1/p_final/state.pt",
                    "table_descriptor": "models/euclid_q1/p_final/descriptor.npy",
                    "feature_bundles": ["datasets/euclid_q1/classifier/features.npz"],
                    "out_dir": "runs/recipe/selection",
                }
            )
        )
        with patch("photoz.training.star_selection.Path.cwd", return_value=self.root):
            cfg = _resolve_config(config)
        self.assertEqual(cfg.packet, self.root / "datasets/euclid_q1/packets/dataset.h5")
        self.assertEqual(cfg.out_dir, self.root / "runs/recipe/selection")
        self.assertEqual(
            cfg.feature_bundles,
            [self.root / "datasets/euclid_q1/classifier/features.npz"],
        )


if __name__ == "__main__":
    from unittest import main

    main()
