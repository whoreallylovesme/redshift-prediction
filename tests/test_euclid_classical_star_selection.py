from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from unittest import TestCase
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import yaml
from numpy.testing import assert_array_equal

from photoz.training.euclid_classical import (
    EuclidClassicalConfig,
    TrainingRows,
    run_train,
    training_rows,
)

SELECTION_SETS = (
    "f_train",
    "valid",
    "cdfs",
    "muse",
    "hos",
    "zval",
    "north",
    "nb",
    "ho",
    "d2",
    "d3",
    "d4",
    "d5",
    "h6",
)
STAR_IDS = {102, 202, 302, 402, 502, 602, 702, 802}
OWNERS = {
    101: 11,
    102: 12,
    103: 13,
    201: 20,
    202: 21,
    301: 30,
    302: 31,
    401: 41,
    402: 42,
    403: 21,
    501: 51,
    502: 52,
    601: 61,
    602: 62,
    701: 71,
    702: 72,
    801: 81,
    802: 82,
}


def make_table(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.zeros((len(ids), 9, 2), np.float32)
    mask = np.ones((len(ids), 9), bool)
    for slot in range(9):
        values[:, slot, 0] = ids + slot / 10
        values[:, slot, 1] = ids + slot / 10 + 0.05
    for i, object_id in enumerate(ids):
        if int(object_id) in STAR_IDS:
            values[i] *= 1000
        if int(object_id) in {101, 201}:
            mask[i, 2] = False
    return values, mask


def write_packet(path: Path, ids: list[int]) -> None:
    object_ids = np.asarray(ids, np.int64)
    values, mask = make_table(object_ids)
    with h5py.File(path, "w") as h:
        h["object_id"] = object_ids
        h["table_values"] = values
        h["table_mask"] = mask
        h["owner_tile"] = np.asarray([OWNERS[o] for o in ids], np.int64)


def write_dataset(root: Path, include_stars: bool) -> None:
    root.mkdir(parents=True)
    train = [101, 102, 103] if include_stars else [101, 103]
    valid = [201, 202] if include_stars else [201]
    north = [301, 302] if include_stars else [301]
    ids = train + valid + north
    values, mask = make_table(np.asarray(ids, np.int64))
    with h5py.File(root / "pilot.h5", "w") as h:
        h["object_id"] = np.asarray(ids, np.int64)
        h["owner_tile"] = np.asarray([OWNERS[o] for o in ids], np.int64)
        h["table_values"] = values
        h["table_mask"] = mask
        h["train_indices"] = np.arange(len(train), dtype=np.int64)
        h["valid_indices"] = np.arange(len(valid), dtype=np.int64) + len(train)
        h["test_indices"] = np.arange(len(north), dtype=np.int64) + len(train) + len(valid)
        h["train_z"] = np.asarray(train, np.float64) / 1000
        h["valid_z"] = np.asarray(valid, np.float64) / 1000

    cdfs = [401, 402, 403] if include_stars else [401]
    write_packet(root / "cdfs.h5", cdfs)
    pd.DataFrame({"object_id": cdfs, "z": np.asarray(cdfs) / 1000}).to_parquet(
        root / "cdfs.parquet"
    )

    ho = [501, 502, 601, 602] if include_stars else [501, 601]
    write_packet(root / "ho.h5", ho)
    fields = [1 if o in {501, 502} else 2 for o in ho]
    np.savez(
        root / "ho_native.npz",
        object_id=np.asarray(ho, np.int64),
        field_code=np.asarray(fields, np.uint8),
    )
    pd.DataFrame({
        "object_id": ho,
        "z_reference": np.asarray(ho) / 1000,
        "reference_status": ["valid_original_reference"] * len(ho),
        "reference_outside_model_grid": [False] * len(ho),
    }).to_parquet(root / "ho_reference.parquet")
    write_packet(root / "nb.h5", [701, 702] if include_stars else [701])
    write_packet(root / "d2.h5", [801, 802] if include_stars else [801])
    np.savez(
        root / "empty_override.npz",
        object_id=np.empty(0, np.int64),
        status=np.empty(0, np.int64),
        table_values=np.empty((0, 9, 2), np.float32),
        table_mask=np.empty((0, 9), bool),
    )
    (root / "split_meta.json").write_text(json.dumps({"zval": {"ids": [103, 401]}}))


def make_config(root: Path, out_dir: Path, star_selection: Path | None) -> EuclidClassicalConfig:
    override = root / "empty_override.npz"
    return EuclidClassicalConfig(
        learner="rf",
        out_dir=out_dir,
        pilot_packet=root / "pilot.h5",
        cdfs_packet=root / "cdfs.h5",
        cdfs_labels=root / "cdfs.parquet",
        ho_packet=root / "ho.h5",
        ho_native=root / "ho_native.npz",
        ho_reference=root / "ho_reference.parquet",
        translated_f_train=override,
        translated_f_valid=override,
        translated_cdfs=override,
        translated_muse=override,
        split_meta=root / "split_meta.json",
        predict_sets={"nb": root / "nb.h5", "d2": root / "d2.h5"},
        threads=1,
        star_selection=star_selection,
    )


class EuclidClassicalStarSelectionTests(TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        write_dataset(self.root / "unfiltered", include_stars=True)
        write_dataset(self.root / "filtered", include_stars=False)
        self.selection_path = self.root / "selection.npz"
        kept = {
            "f_train": [101, 103],
            "valid": [201],
            "cdfs": [401, 403],
            "muse": [501, 601],
            "hos": [501, 601],
            "zval": [103, 401],
            "north": [301],
            "nb": [701],
            "d2": [801],
        }
        np.savez(
            self.selection_path,
            allow_pickle=False,
            **{
                name: np.asarray(kept.get(name, []), np.int64)
                for name in SELECTION_SETS
            },
        )
        self.legacy_cfg = make_config(self.root / "unfiltered", self.root / "legacy_out", None)
        self.selected_cfg = make_config(
            self.root / "unfiltered", self.root / "selected_out", self.selection_path
        )
        self.filtered_cfg = make_config(self.root / "filtered", self.root / "filtered_out", None)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def assert_same_rows(self, left: TrainingRows, right: TrainingRows) -> None:
        assert_array_equal(left.x, right.x)
        assert_array_equal(left.y, right.y)
        assert_array_equal(left.groups, right.groups)
        assert_array_equal(left.valid_z, right.valid_z)
        self.assertEqual(left.rows, right.rows)
        self.assertEqual(left.sets.keys(), right.sets.keys())
        for name in left.sets:
            assert_array_equal(left.sets[name][0], right.sets[name][0])
            assert_array_equal(left.sets[name][1], right.sets[name][1])

    def test_selection_matches_physically_filtered_inputs(self) -> None:
        selected = training_rows(self.selected_cfg)
        expected = training_rows(self.filtered_cfg)

        self.assert_same_rows(selected, expected)
        assert_array_equal(selected.y, [0.101, 0.501, 0.601, 0.201])
        assert_array_equal(selected.groups, [11, 51, 61, 20])
        assert_array_equal(selected.valid_z, [0.201])
        for name, ids in {"valid": [201], "north": [301], "nb": [701], "d2": [801]}.items():
            assert_array_equal(selected.sets[name][0], ids)

    def test_removed_train_row_does_not_affect_median_imputation(self) -> None:
        selected = training_rows(self.selected_cfg)

        expected_median = np.median(np.asarray([501.2, 601.2], np.float32).astype(np.float64))
        self.assertAlmostEqual(selected.x[0, 2], expected_median)
        self.assertAlmostEqual(selected.sets["valid"][1][0, 2], expected_median)
        self.assertLess(expected_median, 1000)

    def test_none_preserves_legacy_rows(self) -> None:
        legacy = training_rows(self.legacy_cfg)

        assert_array_equal(
            legacy.y,
            [0.101, 0.102, 0.402, 0.501, 0.502, 0.601, 0.602, 0.201, 0.202],
        )
        assert_array_equal(legacy.groups, [11, 12, 42, 51, 52, 61, 62, 20, 21])
        assert_array_equal(legacy.valid_z, [0.201, 0.202])
        self.assertEqual(
            legacy.rows,
            {
                "F_TRAIN": {"n": 3, "translated": 0},
                "CDFS": {"n": 2, "translated": 0},
                "MUSE": {"n": 2, "translated": 0},
                "HO_S": {"n": 2, "translated": 0},
                "F_VALID": {"n": 2, "translated": 0},
                "n_train": 9,
            },
        )
        for name, ids in {
            "valid": [201, 202],
            "north": [301, 302],
            "nb": [701, 702],
            "d2": [801, 802],
        }.items():
            assert_array_equal(legacy.sets[name][0], ids)

    def run_classical(self, cfg: EuclidClassicalConfig) -> dict[str, Any]:
        cfg.out_dir.mkdir(parents=True)
        config_path = cfg.out_dir / "config.yaml"
        config_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))

        def fake_fit(*args: Any) -> tuple[np.ndarray, dict[str, float]]:
            query = args[4]
            return np.zeros(len(query), np.float64), {"synthetic": 1.0}

        with (
            patch("photoz.training.euclid_classical.fit_predict", side_effect=fake_fit),
            patch("photoz.training.euclid_classical.photoz_stats", return_value=(0.25,)),
        ):
            run_train(config_path)
        return cast(dict[str, Any], json.loads((cfg.out_dir / "complete.json").read_text()))

    def test_complete_json_records_selection_and_predictions_are_filtered(self) -> None:
        complete = self.run_classical(self.selected_cfg)

        selection = complete["star_selection"]
        self.assertEqual(selection["path"], str(self.selection_path))
        self.assertEqual(
            selection["sha256"], hashlib.sha256(self.selection_path.read_bytes()).hexdigest()
        )
        self.assertEqual(
            selection["counts"]["f_train"], {"input": 3, "kept": 2, "removed": 1}
        )
        self.assertEqual(selection["counts"]["valid"], {"input": 2, "kept": 1, "removed": 1})
        self.assertEqual(selection["counts"]["cdfs"], {"input": 2, "kept": 1, "removed": 1})
        self.assertEqual(selection["counts"]["muse"], {"input": 2, "kept": 1, "removed": 1})
        self.assertEqual(selection["counts"]["hos"], {"input": 2, "kept": 1, "removed": 1})
        self.assertEqual(selection["counts"]["zval"], {"input": 2, "kept": 2, "removed": 0})
        self.assertEqual(selection["counts"]["north"], {"input": 2, "kept": 1, "removed": 1})
        self.assertEqual(selection["counts"]["nb"], {"input": 2, "kept": 1, "removed": 1})
        self.assertEqual(selection["counts"]["d2"], {"input": 2, "kept": 1, "removed": 1})
        self.assertEqual(complete["rows"]["n_train"], 4)
        with np.load(self.selected_cfg.out_dir / "predictions.npz", allow_pickle=False) as preds:
            for name, ids in {"valid": [201], "north": [301], "nb": [701], "d2": [801]}.items():
                assert_array_equal(preds[f"{name}_object_id"], ids)

    def test_complete_json_without_selection_keeps_legacy_schema(self) -> None:
        complete = self.run_classical(self.legacy_cfg)

        self.assertNotIn("star_selection", complete)
        self.assertEqual(complete["rows"]["n_train"], 9)
        with np.load(self.legacy_cfg.out_dir / "predictions.npz", allow_pickle=False) as preds:
            assert_array_equal(preds["valid_object_id"], [201, 202])
            assert_array_equal(preds["north_object_id"], [301, 302])
            assert_array_equal(preds["nb_object_id"], [701, 702])
            assert_array_equal(preds["d2_object_id"], [801, 802])
