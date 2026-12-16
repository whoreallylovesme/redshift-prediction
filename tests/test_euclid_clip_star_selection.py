from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, cast
from unittest import TestCase
from unittest.mock import patch

import h5py
import numpy as np
import torch
from numpy.typing import NDArray

from photoz.training import euclid_clip_finetune as fine


class FakeSelection:
    def __init__(self, kept: dict[str, list[int]], sha256: str = "selection-sha") -> None:
        self.path = Path("frozen/star_selection.npz")
        self.sha256 = sha256
        self.ids = {name: np.asarray(ids, dtype=np.int64) for name, ids in kept.items()}
        self.calls: list[tuple[str, np.ndarray]] = []

    def mask(self, name: str, object_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(object_ids, dtype=np.int64)
        if not np.isin(self.ids[name], ids).all():
            raise ValueError("selection must be a subset of packet ids")
        self.calls.append((name, ids.copy()))
        return np.isin(ids, self.ids[name])


def make_pool(ids: list[int], z: list[float], n_fit: int) -> fine.LabelledPool:
    return fine.LabelledPool(
        ids=np.asarray(ids, dtype=np.int64),
        z=np.asarray(z, dtype=np.float64),
        sources=[Path("pool.h5")],
        source=np.zeros(len(ids), dtype=np.int64),
        row=np.arange(len(ids), dtype=np.int64),
        n_fit=n_fit,
        deep_counts={"cdfs": 0, "muse": 0, "hos": 0},
    )


def make_config(out_dir: Path, selection: Path | None) -> fine.EuclidClipConfig:
    return fine.EuclidClipConfig.model_construct(
        seed=7,
        tag="P_final",
        clip_state=Path("clip.pt"),
        out_dir=out_dir,
        packet=Path("packet.h5"),
        packet_phz=Path("packet_phz.npz"),
        cdfs_packet=Path("cdfs.h5"),
        cdfs_labels=Path("cdfs.parquet"),
        ho_packet=Path("ho.h5"),
        ho_photometry=Path("ho_photometry.npz"),
        ho_reference=Path("ho_reference.parquet"),
        table_override=[],
        eval_sets=[],
        epochs=40,
        z_reweight=0.5,
        zval_size=125,
        zval_seed=20261106,
        device="cpu",
        num_threads=1,
        memory_fraction=0.2,
        inference=None,
        star_selection=selection,
    )


def make_split(
    pool: fine.LabelledPool,
    mask: list[bool],
    selection: FakeSelection | None,
) -> fine.ZvalSplit:
    return fine.ZvalSplit(
        pool=pool,
        overrides={},
        mask=np.asarray(mask, dtype=bool),
        per_bin=[],
        selection=cast(Any, selection),
    )


def packet_for_pool() -> fine.Packet:
    return cast(fine.Packet, SimpleNamespace(
        path=Path("f.h5"),
        ids=np.asarray([10, 11, 12, 20, 21], dtype=np.int64),
        indices={
            "train": np.asarray([0, 1, 2], dtype=np.int64),
            "valid": np.asarray([3, 4], dtype=np.int64),
        },
        f={"owner_tile": np.asarray([100, 101, 102, 200, 201], dtype=np.int64)},
        z={
            "train": np.asarray([0.10, 0.11, 0.12]),
            "valid": np.asarray([0.20, 0.21]),
        },
    ))


def deep_labels(*args: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ids = np.asarray([11, 30, 32, 33], dtype=np.int64)
    tiles = np.asarray([50, 50, 201, 50], dtype=np.int64)
    z = np.asarray([0.11, 0.30, 0.32, 0.33])
    return ids, tiles, z, np.ones(len(ids), dtype=bool)


def empty_deep_labels(*args: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray([], dtype=np.int64),
        np.asarray([], dtype=np.int64),
        np.asarray([], dtype=float),
        np.asarray([], dtype=bool),
    )


class StarSelectionClipTests(TestCase):
    def test_config_exposes_optional_star_selection(self) -> None:
        self.assertIn("star_selection", fine.EuclidClipConfig.model_fields)
        self.assertIsNone(fine.EuclidClipConfig.model_fields["star_selection"].default)

    def test_none_selection_preserves_legacy_pool_and_zval(self) -> None:
        packet = packet_for_pool()
        with (
            patch.object(fine, "cdfs_labels", side_effect=deep_labels),
            patch.object(fine, "ho_labels", side_effect=empty_deep_labels),
        ):
            pool = fine.labelled_pool(
                packet,
                Path("cdfs.h5"),
                Path("cdfs.parquet"),
                Path("ho.h5"),
                Path("photometry.npz"),
                Path("reference.parquet"),
            )
        np.testing.assert_array_equal(pool.ids, [10, 11, 12, 30, 33, 20, 21])
        self.assertEqual(pool.n_fit, 5)
        self.assertEqual(pool.deep_counts, {"cdfs": 2, "muse": 0, "hos": 0})

        cfg = make_config(Path("out"), None)
        expected_mask = np.asarray([False, True, False, False, True, True, False])
        expected_bins = [2] + [0] * (fine.ZVAL_BINS - 1)
        with (
            patch.object(fine, "load_overrides", return_value={}),
            patch.object(fine, "labelled_pool", return_value=pool),
            patch.object(
                fine, "load_star_selection", create=True, return_value=None
            ) as load_selection,
            patch.object(
                fine, "zval_split", return_value=(expected_mask, expected_bins)
            ) as random_split,
        ):
            split = fine.prepare_split(cfg, packet)
        load_selection.assert_called_once_with(None)
        random_split.assert_called_once_with(pool.z, cfg.zval_size, cfg.zval_seed)
        np.testing.assert_array_equal(split.mask, expected_mask)
        self.assertEqual(split.per_bin, expected_bins)
        self.assertIsNone(split.selection)

    def test_legacy_guards_are_computed_before_star_filtering(self) -> None:
        packet = packet_for_pool()
        selection = FakeSelection(
            {
                "f_train": [10, 12],
                "valid": [20],
                "cdfs": [11, 30, 32],
                "muse": [],
                "hos": [],
            }
        )
        if "selection" not in fine.labelled_pool.__code__.co_varnames:
            self.fail("labelled_pool does not accept a selection")
        with (
            patch.object(fine, "cdfs_labels", side_effect=deep_labels),
            patch.object(fine, "ho_labels", side_effect=empty_deep_labels),
        ):
            pool = fine.labelled_pool(
                packet,
                Path("cdfs.h5"),
                Path("cdfs.parquet"),
                Path("ho.h5"),
                Path("photometry.npz"),
                Path("reference.parquet"),
                selection=cast(Any, selection),
            )
        np.testing.assert_array_equal(pool.ids, [10, 12, 30, 20])
        np.testing.assert_array_equal(pool.z, [0.10, 0.12, 0.30, 0.20])
        self.assertEqual(pool.n_fit, 3)
        self.assertEqual(pool.deep_counts, {"cdfs": 1, "muse": 0, "hos": 0})
        calls = {name: ids for name, ids in selection.calls}
        np.testing.assert_array_equal(calls["f_train"], [10, 11, 12])
        np.testing.assert_array_equal(calls["valid"], [20, 21])
        np.testing.assert_array_equal(calls["cdfs"], [11, 30, 32, 33])

    def test_fixed_zval_uses_selection_without_rng_and_recomputes_bins(self) -> None:
        pool = make_pool(
            [100, 101, 102, 103, 104, 105],
            [0.05, 0.20, 0.45, 0.80, 1.40, 2.50],
            4,
        )
        selection = FakeSelection({"zval": [103, 101]})
        cfg = make_config(Path("out"), selection.path)
        packet = packet_for_pool()
        legacy_mask = np.asarray([True, False, False, False, False, False])
        with (
            patch.object(fine, "load_overrides", return_value={}),
            patch.object(fine, "labelled_pool", return_value=pool) as build_pool,
            patch.object(
                fine, "load_star_selection", create=True, return_value=selection
            ) as load_selection,
            patch.object(
                fine, "zval_split", return_value=(legacy_mask, [1])
            ) as random_split,
            patch.object(
                fine.np.random, "default_rng", wraps=np.random.default_rng
            ) as rng,
        ):
            split = fine.prepare_split(cfg, packet)
        load_selection.assert_called_once_with(selection.path)
        build_pool.assert_called_once()
        self.assertIs(build_pool.call_args.kwargs["selection"], selection)
        random_split.assert_not_called()
        rng.assert_not_called()
        self.assertIs(split.selection, selection)
        np.testing.assert_array_equal(split.ids, [101, 103])
        np.testing.assert_array_equal(split.mask, [False, True, False, True, False, False])
        train_ids = split.pool.ids[~split.mask]
        self.assertTrue(len(train_ids))
        self.assertFalse(np.intersect1d(train_ids, split.ids).size)

        edges = np.linspace(0.0, np.log1p(fine.ZVAL_Z_MAX), fine.ZVAL_BINS + 1)
        selected_z = split.z
        expected_bins = [
            int(np.count_nonzero((selected_z >= np.expm1(lo)) & (selected_z < np.expm1(hi))))
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
        self.assertEqual(split.per_bin, expected_bins)
        self.assertEqual(sum(split.per_bin), len(split.ids))

    def test_fixed_zval_rejects_missing_empty_or_train_only_selection(self) -> None:
        pool = make_pool([100, 101, 102], [0.1, 0.2, 0.3], 2)
        cfg = make_config(Path("out"), Path("frozen/star_selection.npz"))
        for selected in ([999], [], [100, 101, 102]):
            with self.subTest(selected=selected):
                selection = FakeSelection({"zval": selected})
                with (
                    patch.object(fine, "load_overrides", return_value={}),
                    patch.object(fine, "labelled_pool", return_value=pool),
                    patch.object(
                        fine, "load_star_selection", create=True, return_value=selection
                    ),
                    patch.object(
                        fine,
                        "zval_split",
                        return_value=(np.asarray([True, False, False]), [1]),
                    ),
                ):
                    with self.assertRaises(ValueError):
                        fine.prepare_split(cfg, packet_for_pool())

    def make_prediction_fixture(
        self, root: Path, selection: FakeSelection | None
    ) -> tuple[fine.Packet, fine.EuclidClipConfig, fine.ZvalSplit, dict[str, Any]]:
        packet = cast(fine.Packet, SimpleNamespace(
            ids=np.asarray([100, 101, 102, 103, 104], dtype=np.int64),
            indices={
                "valid": np.asarray([0, 2, 4], dtype=np.int64),
                "test": np.asarray([1, 3], dtype=np.int64),
            },
            f=object(),
            descriptor=np.zeros((14, 18), dtype=np.float32),
        ))
        eval_sets = []
        for name, ids in (("nb", [200, 201, 202]), ("ho", [300, 301])):
            path = root / f"{name}.h5"
            with h5py.File(path, "w") as handle:
                handle["object_id"] = np.asarray(ids, dtype=np.int64)
            eval_sets.append(fine.EvalSet(name=name, packet=path, phz=root / f"{name}.npz"))
        cfg = make_config(root, selection.path if selection is not None else None)
        cfg.eval_sets = eval_sets
        pool = make_pool([10, 20], [0.1, 0.2], 1)
        split = make_split(pool, [False, True], selection)
        zval = {"image": np.zeros((1, 1), dtype=np.float32)}
        return packet, cfg, split, zval

    def run_prediction_fixture(
        self, selection: FakeSelection | None
    ) -> tuple[
        dict[str, fine.SetPrediction],
        list[tuple[np.ndarray, np.ndarray]],
        list[np.ndarray],
    ]:
        with TemporaryDirectory() as tmp:
            packet, cfg, split, zval = self.make_prediction_fixture(Path(tmp), selection)
            batch_calls: list[tuple[np.ndarray, np.ndarray]] = []
            phz_calls: list[np.ndarray] = []

            def fake_h5_batches(*args: Any, **kwargs: Any) -> object:
                rows, ids = args[1], args[2]
                batch_calls.append((rows.copy(), ids.copy()))
                return object()

            def fake_phz(ids: NDArray[np.int64], lookup: Path | None) -> NDArray[np.bool_]:
                phz_calls.append(ids.copy())
                return np.asarray(ids % 2 == 0, dtype=np.bool_)

            def fake_prediction(
                model: object,
                get: object,
                ids: np.ndarray,
                phz_ok: np.ndarray,
                keep: torch.Tensor,
            ) -> fine.SetPrediction:
                return fine.SetPrediction(
                    object_id=ids.copy(),
                    base=np.zeros(len(ids)),
                    mu=ids.astype(float),
                    s=np.zeros(len(ids)),
                    phz_ok=phz_ok.copy(),
                )

            with (
                patch.object(fine, "h5_batches", side_effect=fake_h5_batches),
                patch.object(fine, "array_batches", return_value=object()),
                patch.object(fine, "phz_available", side_effect=fake_phz),
                patch.object(fine, "set_prediction", side_effect=fake_prediction),
            ):
                predictions = fine.predict_sets(
                    cast(fine.BinNet, object()), cfg, packet, split, zval, torch.device("cpu")
                )
        return predictions, batch_calls, phz_calls

    def test_none_selection_preserves_all_legacy_inference_ids(self) -> None:
        predictions, batches, phz_calls = self.run_prediction_fixture(None)
        self.assertEqual(list(predictions), ["valid", "north", "nb", "ho", "zval"])
        for name, expected in (
            ("valid", [100, 102, 104]),
            ("north", [101, 103]),
            ("nb", [200, 201, 202]),
            ("ho", [300, 301]),
            ("zval", [20]),
        ):
            np.testing.assert_array_equal(predictions[name].object_id, expected)
        for (rows, ids), expected_rows in zip(
            batches, ([0, 2, 4], [1, 3], [0, 1, 2], [0, 1]), strict=True
        ):
            np.testing.assert_array_equal(rows, expected_rows)
            np.testing.assert_array_equal(rows.dtype, np.int64)
            self.assertEqual(len(rows), len(ids))
        self.assertEqual(len(phz_calls), 4)
        for name in ("valid", "north", "nb", "ho"):
            prediction = predictions[name]
            np.testing.assert_array_equal(
                prediction.phz_ok, prediction.object_id % 2 == 0
            )
        np.testing.assert_array_equal(predictions["zval"].phz_ok, [False])

    def test_all_inference_panels_filter_rows_ids_and_phz_together(self) -> None:
        selection = FakeSelection(
            {
                "valid": [104, 100],
                "north": [103],
                "nb": [202, 200],
                "ho": [],
                "zval": [20],
            }
        )
        predictions, batches, phz_calls = self.run_prediction_fixture(selection)
        for name, expected in (
            ("valid", [100, 104]),
            ("north", [103]),
            ("nb", [200, 202]),
            ("ho", []),
            ("zval", [20]),
        ):
            prediction = predictions[name]
            np.testing.assert_array_equal(prediction.object_id, expected)
            self.assertEqual(len(prediction.object_id), len(prediction.phz_ok))
        for name in ("valid", "north", "nb", "ho"):
            prediction = predictions[name]
            np.testing.assert_array_equal(
                prediction.phz_ok, prediction.object_id % 2 == 0
            )
        np.testing.assert_array_equal(predictions["zval"].phz_ok, [False])
        for (rows, ids), expected_rows, expected_ids in zip(
            batches,
            ([0, 4], [3], [0, 2], []),
            ([100, 104], [103], [200, 202], []),
            strict=True,
        ):
            np.testing.assert_array_equal(rows, expected_rows)
            np.testing.assert_array_equal(ids, expected_ids)
        for actual, expected in zip(
            phz_calls, ([100, 104], [103], [200, 202], []), strict=True
        ):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(len(selection.calls), 4)

    def test_run_train_aligns_fvalid_truth_and_writes_selection_meta(self) -> None:
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = make_config(out, Path("frozen/star_selection.npz"))
            selection = FakeSelection(
                {"valid": [20], "north": [30], "zval": [20]}, sha256="abc123"
            )
            pool = make_pool([10, 20], [0.1, 0.2], 1)
            split = make_split(pool, [False, True], selection)
            packet = SimpleNamespace(
                ids=np.asarray([10, 20, 21, 30], dtype=np.int64),
                indices={
                    "train": np.asarray([0], dtype=np.int64),
                    "valid": np.asarray([1, 2], dtype=np.int64),
                    "test": np.asarray([3], dtype=np.int64),
                },
                z={
                    "train": np.asarray([0.1]),
                    "valid": np.asarray([0.2, 0.21]),
                },
                descriptor=np.zeros((14, 18), dtype=np.float32),
                close=lambda: None,
            )
            predictions = {
                "valid": fine.SetPrediction(
                    object_id=np.asarray([20], dtype=np.int64),
                    base=np.zeros(1),
                    mu=np.log1p(np.asarray([0.25])),
                    s=np.zeros(1),
                    phz_ok=np.zeros(1, dtype=bool),
                ),
                "zval": fine.SetPrediction(
                    object_id=np.asarray([20], dtype=np.int64),
                    base=np.zeros(1),
                    mu=np.log1p(np.asarray([0.2])),
                    s=np.zeros(1),
                    phz_ok=np.zeros(1, dtype=bool),
                ),
            }
            metric_calls: list[tuple[np.ndarray, np.ndarray]] = []

            def metrics(z_true: np.ndarray, z_pred: np.ndarray) -> dict[str, Any]:
                metric_calls.append((z_true.copy(), z_pred.copy()))
                return {"n": len(z_true), "nmad": 0.0, "bias": 0.0, "outliers": 0.0}

            history = [
                {"valid": {"n": 1, "nmad": 0.0, "bias": 0.0, "outliers": 0.0}}
            ]
            with (
                patch.object(fine, "load_config", return_value=cfg),
                patch.object(fine, "pick_device", return_value=torch.device("cpu")),
                patch.object(fine, "configure_torch"),
                patch.object(fine, "Packet", return_value=packet),
                patch.object(fine, "prepare_split", return_value=split),
                patch.object(fine, "pool_arrays", return_value={}),
                patch.object(fine, "build_model", return_value=object()),
                patch.object(fine, "fine_tune", return_value=history),
                patch.object(fine, "predict", return_value=(np.zeros(1), np.asarray([0.1]))),
                patch.object(fine, "state_copy", return_value={}),
                patch.object(fine.torch, "save"),
                patch.object(fine, "predict_sets", return_value=predictions),
                patch.object(fine, "save_predictions"),
                patch.object(fine, "photoz_metrics", side_effect=metrics),
            ):
                fine.run_train(Path("config.yaml"))

            self.assertEqual(len(metric_calls), 1)
            np.testing.assert_array_equal(metric_calls[0][0], [0.2])
            np.testing.assert_allclose(metric_calls[0][1], [0.25])
            meta = json.loads((out / "P_final_7.json").read_text())
            self.assertEqual(meta["star_selection"]["path"], "frozen/star_selection.npz")
            self.assertEqual(meta["star_selection"]["sha256"], "abc123")
            self.assertEqual(
                meta["star_selection"]["applied"],
                {
                    "labelled_pool": 2,
                    "train": 1,
                    "zval": 1,
                    "predictions": {"valid": 1, "zval": 1},
                },
            )
            self.assertEqual(meta["metric_partitions"]["fvalid_gated"], "selected_F_VALID")
            self.assertEqual(meta["zval_mode"], "fixed_selection")
            self.assertEqual(meta["n_train"], 1)
            self.assertEqual(meta["n_zval"], 1)
            self.assertEqual(meta["zval"]["n"], 1)
            self.assertEqual(meta["zval"]["ids"], [20])
            train_hash = hashlib.sha256(
                np.asarray([10], dtype="<i8").tobytes()
            ).hexdigest()
            zval_hash = hashlib.sha256(
                np.asarray([20], dtype="<i8").tobytes()
            ).hexdigest()
            self.assertEqual(meta["train_ids_sha256"], train_hash)
            self.assertEqual(meta["zval"]["ids_sha256"], zval_hash)
