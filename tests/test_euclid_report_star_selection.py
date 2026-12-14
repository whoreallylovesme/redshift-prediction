from __future__ import annotations

import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import TestCase

import h5py
import numpy as np
import pandas as pd
from pydantic import ValidationError

from photoz import euclid_report as report_driver
from photoz.data import euclid_report as report_data
from photoz.data.euclid_report import (
    LabelSet,
    PhosphorosSource,
    ReportConfig,
    SeedStack,
    classical_frames,
    classical_series,
    eval_blocks,
    field_labels,
    hetdex_inputs,
    label_facts,
    load_predictions,
    north_frame,
    north_table,
    phosphoros_series,
    sources_frame,
    zval_inputs,
)
from photoz.data.star_selection import StarSelection, load_star_selection

SELECTION_SETS = (
    "f_train", "valid", "cdfs", "muse", "hos", "zval", "north", "nb", "ho",
    "d2", "d3", "d4", "d5", "h6",
)


def selection_file(root: Path, **sets: Any) -> StarSelection:
    values = {name: np.asarray(sets.get(name, []), dtype=np.int64) for name in SELECTION_SETS}
    path = root / "selection.npz"
    np.savez(path, allow_pickle=False, **values)
    selection = load_star_selection(path)
    assert selection is not None
    return selection


def selected_call(test: TestCase, function: Any, *args: Any, selection: StarSelection,
                  **kwargs: Any) -> Any:
    test.assertIn("selection", inspect.signature(function).parameters, function.__name__)
    return function(*args, selection=selection, **kwargs)


def stack(ids: list[int], values: list[float], seeds: int = 2) -> SeedStack:
    z = np.asarray(values, dtype=float)
    return SeedStack(
        ids=np.asarray(ids, dtype=np.int64),
        z=np.tile(z, (seeds, 1)),
        s=np.full((seeds, len(ids)), 0.1),
    )


def write_predictions(directory: Path, tag: str, seed: int,
                      panels: dict[str, tuple[list[int], list[float]]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    values: dict[str, np.ndarray] = {}
    for name, (ids, predictions) in panels.items():
        z = np.asarray(predictions, dtype=float)
        values[f"{name}_object_id"] = np.asarray(ids, dtype=np.int64)
        values[f"{name}_base"] = np.zeros(len(ids))
        values[f"{name}_mu"] = np.log1p(z)
        values[f"{name}_s"] = np.full(len(ids), 0.1)
    np.savez(directory / f"{tag}_{seed}_pred.npz", allow_pickle=False, **values)


def config_values(root: Path) -> dict[str, Any]:
    phosphoros = {"files": [], "hetdex": root / "h6_pub.parquet"}
    return {
        "seeds": [7], "meta_dir": root / "meta", "pred_dir": root / "pred",
        "clip_dir": root / "clip", "clip_seeds": [], "classical_dir": root / "classical",
        "learners": [], "out_dir": root / "out", "packet": root / "packet.h5",
        "phz_lookup": root / "phz.npz", "cdfs_packet": root / "cdfs.h5",
        "cdfs_labels": root / "cdfs.parquet", "cdfs_phz": root / "cdfs_phz.npz",
        "ho_packet": root / "ho.h5", "ho_photometry": root / "ho_native.npz",
        "ho_reference": root / "ho_reference.parquet", "ho_phz": root / "ho_phz.npz",
        "north_labels": root / "north.parquet", "extra_sets": {},
        "hetdex_packet": root / "h6.h5", "hetdex_labels": root / "h6_labels.parquet",
        "hetdex_meta": root / "h6_meta.parquet", "hetdex_phz": root / "h6_phz.npz",
        "phosphoros": phosphoros, "phosphoros_zpf": phosphoros,
        "store_rows": root / "store.npz",
    }


class StarSelectionReportTests(TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.selection = selection_file(
            self.root,
            f_train=[1], valid=[3], cdfs=[21], muse=[31], hos=[33], zval=[11, 13],
            north=[51], nb=[61], ho=[31, 33], d2=[41], h6=[71],
        )
        self._make_packets()
        self._make_labels()
        values = config_values(self.root)
        values.update(
            extra_sets={
                "d2": LabelSet(
                    labels=self.root / "d2.parquet", column="z_desi",
                    packet=self.root / "d2.h5", phz=self.root / "d2_phz.npz", source="DESI",
                )
            },
            phosphoros=PhosphorosSource(
                files=[self.root / "pub.parquet"], hetdex=self.root / "h6_pub.parquet"
            ),
            phosphoros_zpf=PhosphorosSource(
                files=[self.root / "zpf.parquet"], hetdex=self.root / "h6_zpf.parquet"
            ),
        )
        self.cfg = ReportConfig.model_construct(**values)
        self.preds = {
            "valid": stack([3], [0.3]), "north": stack([51], [0.51]),
            "nb": stack([61], [0.61]), "ho": stack([31, 33], [0.31, 0.33]),
            "d2": stack([41], [0.41]), "h6": stack([71], [0.71]),
        }
        self.classical = {"catboost": classical_series(self.root / "classical.npz")}

    def _make_packets(self) -> None:
        with h5py.File(self.root / "packet.h5", "w") as h:
            h["object_id"] = np.array([1, 2, 3, 4], dtype=np.int64)
            h["owner_tile"] = np.array([1, 2, 3, 4], dtype=np.int64)
            h["train_indices"] = np.array([0, 1])
            h["valid_indices"] = np.array([2, 3])
            h["train_z"] = np.array([0.1, 0.2])
            h["valid_z"] = np.array([0.3, 0.4])
            h["raw_photometry_flux_ujy"] = np.array([[10.0], [20.0], [30.0], [40.0]])
            h.attrs["bands_json"] = json.dumps(["VIS"])
            h["label_source_lookup"] = np.array([b"spec"])
            h["train_label_source_code"] = np.zeros(2, dtype=np.int64)
            h["valid_label_source_code"] = np.zeros(2, dtype=np.int64)
        for name, ids, tiles in (
            ("cdfs", [21, 22], [21, 22]), ("ho", [31, 32, 33, 34], [31, 32, 33, 34]),
            ("d2", [41, 42], [41, 42]), ("h6", [71, 72], [71, 72]),
        ):
            with h5py.File(self.root / f"{name}.h5", "w") as h:
                h["object_id"] = np.asarray(ids, dtype=np.int64)
                h["owner_tile"] = np.asarray(tiles, dtype=np.int64)
        np.savez(
            self.root / "ho_native.npz", object_id=np.array([31, 32, 33, 34]),
            bands=np.array(["VIS"]), valid=np.ones((4, 1), dtype=bool),
            flux=np.array([[31.0], [32.0], [33.0], [34.0]]),
            field_code=np.array([1, 1, 2, 2]), tile=np.array([31, 32, 33, 34]),
        )

    def _make_labels(self) -> None:
        pd.DataFrame({"object_id": [21, 22], "z": [0.21, 0.22], "kind": [1, 2]}).to_parquet(
            self.root / "cdfs.parquet", index=False
        )
        pd.DataFrame({"object_id": [41, 42], "z_desi": [0.41, 0.42]}).to_parquet(
            self.root / "d2.parquet", index=False
        )
        pd.DataFrame(
            {
                "object_id": [51, 52, 61, 62], "z_strong": [0.51, 0.52, 0.61, 0.62],
                "vis": [20.0, 21.0, 22.0, 23.0], "phz": [0.5, 0.5, 0.6, 0.6],
                "tile": [51, 52, 61, 62], "subset": ["N-A", "N-A", "N-B", "N-B"],
                "source": ["DESI"] * 4, "program": ["test"] * 4,
            }
        ).to_parquet(self.root / "north.parquet", index=False)
        pd.DataFrame(
            {
                "object_id": [31, 32, 33, 34], "z_reference": [0.31, 0.32, 0.33, 0.34],
                "reference_status": [report_data.VALID_REFERENCE] * 4,
                "reference_outside_model_grid": [False] * 4,
                "reference_source_family": ["MUSE", "MUSE", "HOS", "HOS"],
            }
        ).to_parquet(self.root / "ho_reference.parquet", index=False)
        pd.DataFrame({"object_id": [71, 72], "z": [0.71, 0.72]}).to_parquet(
            self.root / "h6_labels.parquet", index=False
        )
        pd.DataFrame(
            {"object_id": [71, 72], "stratum": ["oii", "oii"], "vis": [20.0, 21.0]}
        ).to_parquet(self.root / "h6_meta.parquet", index=False)
        for name, ids in (
            ("phz", [1, 2, 3, 4, 11, 12, 13]), ("cdfs_phz", [21, 22]),
            ("ho_phz", [31, 32, 33, 34]), ("d2_phz", [41, 42]), ("h6_phz", [71, 72]),
        ):
            np.savez(
                self.root / f"{name}.npz", object_id=np.asarray(ids, dtype=np.int64),
                PHZ_MEDIAN=np.asarray(ids, dtype=float) / 100,
            )
        ids = [3, 4, 31, 32, 33, 34, 41, 42, 51, 52, 61, 62]
        for name in ("pub", "zpf"):
            median = np.asarray(ids, dtype=float) / 100
            pd.DataFrame(
                {
                    "object_id": ids, "ppub_median": median,
                    "ppub_lo68": median - 0.05, "ppub_hi68": median + 0.05,
                }
            ).to_parquet(self.root / f"{name}.parquet", index=False)
            pd.DataFrame(
                {
                    "object_id": [71, 72], "ppub_median": [0.7, 0.72],
                    "ppub_lo68": [0.65, 0.67], "ppub_hi68": [0.75, 0.77],
                }
            ).to_parquet(self.root / f"h6_{name}.parquet", index=False)
        classical: dict[str, np.ndarray] = {}
        for name, ids in (
            ("valid", [3, 4]), ("north", [51, 52]), ("nb", [61, 62]), ("d2", [41, 42]),
            ("d3", []), ("d4", []), ("d5", []), ("h6", [71, 72]),
        ):
            classical[f"{name}_object_id"] = np.asarray(ids, dtype=np.int64)
            classical[f"{name}_z"] = np.asarray(ids, dtype=float) / 100
        np.savez(self.root / "classical.npz", allow_pickle=False, **classical)
        np.savez(
            self.root / "store.npz", object_id=np.array([1]), tile=np.array([1]),
            image_available=np.array([True]), image_complete=np.array([True]),
            table_available=np.array([True]), ssl_keep=np.array([True]),
        )

    def test_report_config_has_selection_and_complete_optional_baseline(self) -> None:
        self.assertIn("star_selection", ReportConfig.model_fields)
        values = config_values(self.root)
        cfg = ReportConfig(**values)
        self.assertIsNone(cfg.star_selection)
        self.assertIsNone(cfg.baseline_tag)
        with self.assertRaises(ValidationError):
            ReportConfig(**values, baseline_tag="P_final")
        complete = ReportConfig(
            **values, star_selection=self.selection.path, baseline_tag="P_final",
            baseline_pred_dir=self.root / "baseline_pred",
            baseline_meta_dir=self.root / "baseline_meta",
        )
        self.assertEqual(complete.star_selection, self.selection.path)

    def test_full_baseline_and_filtered_new_have_identical_selected_order(self) -> None:
        panels = {
            "valid": ([1, 2, 3], [0.1, 0.2, 0.3]),
            "zval": ([11, 12, 13], [0.11, 0.12, 0.13]),
        }
        selected_panels = {
            "valid": ([3], [0.3]), "zval": ([11, 13], [0.11, 0.13])
        }
        write_predictions(self.root / "baseline", "P_final", 7, panels)
        write_predictions(self.root / "new", "P_no_stars", 7, selected_panels)
        baseline = selected_call(
            self, load_predictions, self.root / "baseline", "P_final", [7], selection=self.selection
        )
        new = selected_call(
            self, load_predictions, self.root / "new", "P_no_stars", [7], selection=self.selection
        )
        for name in panels:
            np.testing.assert_array_equal(baseline[name].ids, new[name].ids)
            np.testing.assert_allclose(baseline[name].z, new[name].z)
        legacy = load_predictions(self.root / "baseline", "P_final", [7])
        np.testing.assert_array_equal(legacy["valid"].ids, [1, 2, 3])

    def test_zval_truth_and_comparators_follow_the_same_selected_ids(self) -> None:
        selection = selection_file(self.root, zval=[3, 21])
        metas = {"run": {"zval": {"ids": [3, 31, 21], "z": [0.03, 0.31, 0.21]}}}
        zval = stack([3, 21], [0.03, 0.21])
        z, methods = selected_call(
            self, zval_inputs, self.cfg, metas, zval, selection=selection
        )
        np.testing.assert_allclose(z, [0.03, 0.21])
        np.testing.assert_allclose(methods["ml"], [0.03, 0.21])
        np.testing.assert_allclose(methods["poff"], [0.03, 0.21])
        self.assertTrue(hasattr(report_data, "zval_tiles"), "zval tile join is missing")
        np.testing.assert_array_equal(report_data.zval_tiles(self.cfg, zval.ids), [3, 21])
        full_z, full_methods = zval_inputs(
            self.cfg, metas, stack([3, 31, 21], [0.03, 0.31, 0.21])
        )
        np.testing.assert_allclose(full_z, [0.03, 0.31, 0.21])
        np.testing.assert_allclose(full_methods["poff"], [0.03, 0.31, 0.21])

    def test_eval_blocks_and_hetdex_use_selected_packets(self) -> None:
        blocks = selected_call(
            self, eval_blocks, self.cfg, self.preds, north_table(self.root / "north.parquet"),
            selection=self.selection,
        )
        by_name = {block.name: block for block in blocks}
        np.testing.assert_allclose(by_name["F_VALID"].z, [0.3])
        np.testing.assert_array_equal(by_name["F_VALID"].tiles, [3])
        np.testing.assert_allclose(by_name["D2"].z, [0.41])
        np.testing.assert_array_equal(by_name["D2"].tiles, [41])
        np.testing.assert_allclose(by_name["HO_F_MUSE"].z, [0.31])
        np.testing.assert_allclose(by_name["HO_S"].z, [0.33])
        z, tiles, stratum, comps, widths = selected_call(
            self, hetdex_inputs, self.cfg, self.preds["h6"], selection=self.selection
        )
        np.testing.assert_allclose(z, [0.71])
        np.testing.assert_array_equal(tiles, [71])
        self.assertEqual(stratum.tolist(), ["oii"])
        self.assertTrue(all(np.isfinite(v).all() for v in comps.values()))
        self.assertTrue(np.isfinite(widths).all())

    def test_field_classical_and_sources_join_without_star_nan_rows(self) -> None:
        nt = north_table(self.root / "north.parquet")
        pub = phosphoros_series([self.root / "pub.parquet"])
        zpf = phosphoros_series([self.root / "zpf.parquet"])
        north = north_frame(self.preds, nt, pub, zpf, include_incomplete=True)
        hetdex = report_data.hetdex_frame(self.cfg, self.preds["h6"], include_incomplete=True)
        fields = selected_call(self, field_labels, self.cfg, hetdex, selection=self.selection)
        np.testing.assert_allclose(fields["F"][0], [0.1, 0.3, 0.21, 0.31])
        np.testing.assert_allclose(fields["S"][0], [0.33])
        np.testing.assert_allclose(fields["N"][0], [0.51, 0.61, 0.41, 0.71])
        north_common = north.loc[np.isfinite(north[["z", "ml", "ppub", "zpf", "poff"]]).all(axis=1)]
        h6_common = hetdex.loc[np.isfinite(hetdex[["z", "ml", "ppub", "poff"]]).all(axis=1)]
        classical, sets = selected_call(
            self, classical_frames, self.cfg, north_common, h6_common, self.preds, nt,
            self.classical, selection=self.selection,
        )
        self.assertEqual(classical.index.tolist(), [51, 61])
        self.assertTrue(np.isfinite(classical[["ml", "catboost"]]).all().all())
        by_name = {name: (frame, z, tiles) for name, frame, z, tiles in sets}
        for name in ("D2", "F_VALID", "HETDEX"):
            frame, _, _ = by_name[name]
            self.assertTrue(all(np.isfinite(v).all() for v in frame.values()), name)
        np.testing.assert_allclose(by_name["F_VALID"][1], [0.3])
        eligible = selected_call(
            self, sources_frame, self.cfg, north, hetdex, self.preds, nt, pub, zpf,
            self.classical, selection=self.selection, include_incomplete=True,
        )
        d2 = eligible.loc[eligible._set == "d2"]
        self.assertEqual(d2.object_id.tolist(), [41])
        self.assertTrue(np.isfinite(d2[["z", "ml", "ppub", "zpf", "poff", "catboost"]]).all().all())

    def test_facts_report_selected_counts_and_selection_provenance(self) -> None:
        meta = {
            "deep_counts": {"cdfs": 1}, "n_train": 1,
            "args": {key: 1 for key in report_data.MODEL_ARGS},
        }
        facts = selected_call(self, label_facts, self.cfg, meta, 2, 1, selection=self.selection)
        self.assertEqual((facts["F_train_n"], facts["F_valid_n"]), (1, 1))
        self.assertEqual(facts["CDFS_kind"], {"spec(1)": 1, "grism(2)": 0})
        self.assertEqual(facts["d2_n"], 1)
        self.assertEqual(sum(facts["N_labels_by_source_program"].values()), 2)
        self.assertEqual(set(facts["HO_by_field_family"]), {"1/MUSE", "2/HOS"})
        self.assertTrue(hasattr(report_data, "selection_facts"), "selection audit is missing")
        audit = report_data.selection_facts(self.selection, self.preds)
        self.assertEqual(audit["path"], str(self.selection.path))
        self.assertEqual(audit["sha256"], self.selection.sha256)
        self.assertEqual(audit["counts"]["valid"], 1)
        self.assertEqual(audit["counts"]["zval"], 2)
        self.assertEqual(audit["prediction_counts"]["h6"], 1)

    def test_zval_tiles_follow_the_admitted_pool_source_for_overlapping_ids(self) -> None:
        with h5py.File(self.root / "ho.h5", "w") as handle:
            handle["object_id"] = np.asarray([21, 32, 33, 34], dtype=np.int64)
            handle["owner_tile"] = np.asarray([99, 32, 33, 34], dtype=np.int64)
        np.savez(
            self.root / "ho_native.npz",
            object_id=np.asarray([21, 32, 33, 34]),
            bands=np.asarray(["VIS"]),
            valid=np.ones((4, 1), dtype=bool),
            flux=np.asarray([[31.0], [32.0], [33.0], [34.0]]),
            field_code=np.asarray([1, 1, 2, 2]),
            tile=np.asarray([99, 32, 33, 34]),
        )
        pd.DataFrame(
            {
                "object_id": [21, 32, 33, 34],
                "z_reference": [0.31, 0.32, 0.33, 0.34],
                "reference_status": [report_data.VALID_REFERENCE] * 4,
                "reference_outside_model_grid": [False] * 4,
                "reference_source_family": ["MUSE", "MUSE", "HOS", "HOS"],
            }
        ).to_parquet(self.root / "ho_reference.parquet", index=False)
        selection = selection_file(self.root, cdfs=[21], muse=[21], zval=[21])
        tiles = report_data.zval_tiles(
            self.cfg, np.asarray([21], dtype=np.int64), selection=selection
        )
        np.testing.assert_array_equal(tiles, [21])

    def test_truth_comparison_is_nan_safe(self) -> None:
        left = np.asarray([np.nan, 0.7, 0.8])
        right = np.asarray([np.nan, 0.7, 0.8])
        self.assertTrue(report_driver._same_truth(left, right))
        self.assertFalse(report_driver._same_truth(left, np.asarray([np.nan, 0.7, 0.9])))
