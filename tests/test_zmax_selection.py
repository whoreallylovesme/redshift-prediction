from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from lib.utils.artifacts import sha256_file
from photoz.data.star_selection import SELECTION_SETS, StarSelection, load_star_selection
from photoz.training.zmax_selection import ZmaxSelectionConfig, run_build


class ZmaxSelectionTest(TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.base_selection = self.root / "base_selection.npz"
        self.config_path = self.root / "zmax_selection.yaml"
        self.out_dir = self.root / "output"
        z = np.asarray([1.0, 1.5, 1.500001, np.nan, 0.25], dtype=np.float64)
        self.ids: dict[str, NDArray[np.int64]] = {
            "f_train": np.arange(100, 105, dtype=np.int64),
            "valid": np.arange(105, 110, dtype=np.int64),
            "cdfs": np.arange(200, 205, dtype=np.int64),
            "muse": np.arange(300, 305, dtype=np.int64),
            "hos": np.arange(300, 305, dtype=np.int64),
            "ho": np.arange(300, 305, dtype=np.int64),
            "zval": np.asarray([100, 105, 202, 301], dtype=np.int64),
            "north": np.arange(400, 405, dtype=np.int64),
            "nb": np.arange(410, 415, dtype=np.int64),
            "d2": np.arange(500, 505, dtype=np.int64),
            "d3": np.arange(510, 515, dtype=np.int64),
            "d4": np.arange(520, 525, dtype=np.int64),
            "d5": np.arange(530, 535, dtype=np.int64),
            "h6": np.arange(600, 605, dtype=np.int64),
        }
        self.write_base_selection()
        packet_ids = np.concatenate(
            [self.ids["f_train"], self.ids["valid"], self.ids["north"]]
        )
        with h5py.File(self.root / "packet.h5", "w") as handle:
            handle["object_id"] = packet_ids
            handle["train_indices"] = np.arange(0, 5, dtype=np.int64)
            handle["valid_indices"] = np.arange(5, 10, dtype=np.int64)
            handle["test_indices"] = np.arange(10, 15, dtype=np.int64)
            handle["train_z"] = z
            handle["valid_z"] = z
        self.write_labels("cdfs.parquet", "z", self.ids["cdfs"], z)
        cdfs = pd.read_parquet(self.root / "cdfs.parquet")
        pd.concat(
            [cdfs, pd.DataFrame({"object_id": [100], "z": [1.0]})],
            ignore_index=True,
        ).to_parquet(self.root / "cdfs.parquet", index=False)
        self.write_labels("ho_reference.parquet", "z_reference", self.ids["ho"], z)
        ho = pd.read_parquet(self.root / "ho_reference.parquet")
        pd.concat(
            [ho, pd.DataFrame({"object_id": [100], "z_reference": [1.0]})],
            ignore_index=True,
        ).to_parquet(self.root / "ho_reference.parquet", index=False)
        north_ids = np.concatenate([self.ids["north"], self.ids["nb"]])
        self.write_labels(
            "north_labels.parquet", "z_strong", north_ids, np.concatenate([z, z])
        )
        north = pd.read_parquet(self.root / "north_labels.parquet")
        pd.concat(
            [north, pd.DataFrame({"object_id": [100, 999], "z_strong": [9.0, 0.2]})],
            ignore_index=True,
        ).to_parquet(self.root / "north_labels.parquet", index=False)
        for name in ("d2", "d3", "d4", "d5"):
            self.write_labels(f"{name}.parquet", f"z_{name}", self.ids[name], z)
        self.write_labels("h6_labels.parquet", "z", self.ids["h6"], z)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write_base_selection(self) -> None:
        np.savez(self.base_selection, allow_pickle=False, **self.ids)

    def write_labels(
        self,
        filename: str,
        column: str,
        ids: NDArray[np.int64],
        z: NDArray[np.float64],
    ) -> None:
        pd.DataFrame(
            {"object_id": ids[:-1].copy(), column: z[:-1].copy()}
        ).to_parquet(self.root / filename, index=False)

    def config_data(self) -> dict[str, object]:
        return {
            "model": "euclid_zmax_selection",
            "base_selection": self.base_selection.name,
            "expected_sha256": sha256_file(self.base_selection),
            "zmax": 1.5,
            "out_dir": self.out_dir.name,
            "packet": "packet.h5",
            "cdfs_labels": "cdfs.parquet",
            "ho_reference": "ho_reference.parquet",
            "north_labels": "north_labels.parquet",
            "extra_sets": {
                name: {"labels": f"{name}.parquet", "column": f"z_{name}"}
                for name in ("d2", "d3", "d4", "d5")
            },
            "h6_labels": "h6_labels.parquet",
        }

    def write_config(self, **overrides: object) -> None:
        data = self.config_data()
        data.update(overrides)
        self.config_path.write_text(json.dumps(data), encoding="utf-8")

    def run_builder(self) -> None:
        self.write_config()
        with patch("photoz.training.zmax_selection.Path.cwd", return_value=self.root):
            run_build(self.config_path)

    def load_output(self) -> StarSelection:
        selection = load_star_selection(self.out_dir / "selection.npz")
        self.assertIsNotNone(selection)
        assert selection is not None
        return selection

    def test_threshold_equality_nan_and_missing_are_kept(self) -> None:
        self.run_builder()
        selection = self.load_output()
        self.assertEqual(set(selection.ids), set(SELECTION_SETS))
        for name in SELECTION_SETS:
            with self.subTest(name=name):
                expected = (
                    np.asarray([100, 105, 301], dtype=np.int64)
                    if name == "zval"
                    else self.ids[name][[0, 1, 3, 4]]
                )
                np.testing.assert_array_equal(selection.ids[name], expected)
                self.assertEqual(selection.ids[name].dtype, np.int64)

    def test_all_counts_and_input_output_sha_are_audited(self) -> None:
        self.run_builder()
        selection = self.load_output()
        audit = json.loads((self.out_dir / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["zmax"], 1.5)
        self.assertEqual(audit["nan_policy"], "keep")
        self.assertEqual(
            audit["inputs"]["base_selection"]["sha256"], sha256_file(self.base_selection)
        )
        self.assertEqual(audit["outputs"]["selection"]["sha256"], selection.sha256)
        for name in SELECTION_SETS:
            with self.subTest(name=name):
                if name == "zval":
                    expected = {"input": 4, "removed": 1, "kept": 3, "nan_kept": 0}
                else:
                    expected = {
                        "input": 5,
                        "removed": 1,
                        "kept": 4,
                        "nan_kept": 1 if name in {"f_train", "valid", "north"} else 2,
                    }
                counts = audit["counts"]["sets"][name]
                for key, value in expected.items():
                    self.assertEqual(counts[key], value)
                self.assertEqual(counts["max_kept_z"], 1.5)

    def test_base_selection_sha_mismatch_is_rejected(self) -> None:
        self.write_config(expected_sha256="0" * 64)
        with patch("photoz.training.zmax_selection.Path.cwd", return_value=self.root):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                run_build(self.config_path)
        self.assertFalse(self.out_dir.exists())

    def test_zval_rejects_conflicting_supervised_labels(self) -> None:
        path = self.root / "ho_reference.parquet"
        reference = pd.read_parquet(path)
        reference.loc[reference.object_id == 100, "z_reference"] = 1.25
        reference.to_parquet(path, index=False)
        with self.assertRaisesRegex(ValueError, "zval.*conflict"):
            self.run_builder()

    def test_zval_requires_coverage_from_supervised_sources_only(self) -> None:
        self.ids["zval"] = np.asarray([100, 105, 202, 301, 999], dtype=np.int64)
        self.write_base_selection()
        with self.assertRaisesRegex(ValueError, "zval.*coverage"):
            self.run_builder()

    def test_zval_requires_finite_labels(self) -> None:
        self.ids["zval"] = np.asarray([100, 103], dtype=np.int64)
        self.write_base_selection()
        with self.assertRaisesRegex(ValueError, "zval.*finite"):
            self.run_builder()

    def test_incomplete_output_is_backed_up_and_complete_rerun_is_exclusive(self) -> None:
        self.out_dir.mkdir()
        sentinel = self.out_dir / "partial.txt"
        sentinel.write_text("incomplete", encoding="utf-8")
        self.run_builder()
        backups = list(self.root.glob("output.incomplete-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / "partial.txt").read_text(), "incomplete")
        first_sha = sha256_file(self.out_dir / "selection.npz")
        with patch("photoz.training.zmax_selection.Path.cwd", return_value=self.root):
            with self.assertRaises(FileExistsError):
                run_build(self.config_path)
        self.assertEqual(sha256_file(self.out_dir / "selection.npz"), first_sha)
        self.assertEqual(list(self.root.glob("output.incomplete-*")), backups)

    def test_config_forbids_extras_and_requires_finite_zmax(self) -> None:
        with self.assertRaises(ValueError):
            ZmaxSelectionConfig.model_validate({**self.config_data(), "unknown": True})
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(zmax=value), self.assertRaises(ValueError):
                ZmaxSelectionConfig.model_validate({**self.config_data(), "zmax": value})


if __name__ == "__main__":
    from unittest import main

    main()
