from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import h5py
import numpy as np
import torch
import yaml

from lib.utils.artifacts import sha256_file
from photoz.data.star_selection import SELECTION_SETS
from photoz.training.star_features import image_features
from photoz.training.star_selection import run_build

STAR_IDS = {20, 50, 70, 100}
EVAL_NAMES = ("nb", "d2", "d3", "d4", "d5", "h6")


def normalizer() -> dict[str, object]:
    return {
        "scale_ujy": [1.0] * 4,
        "mean": [0.0] * 8,
        "std": [1.0] * 8,
    }


class FakeClassifier:
    def predict(self, pixel84: np.ndarray, pfinal514: np.ndarray) -> SimpleNamespace:
        self._check_features(pixel84, pfinal514)
        prediction = np.where(
            pfinal514[:, 0] < 0,
            0,
            np.where(pfinal514[:, 0] > 0.15, 2, 1),
        ).astype(np.int64)
        return SimpleNamespace(prediction=prediction)

    @staticmethod
    def _check_features(pixel84: np.ndarray, pfinal514: np.ndarray) -> None:
        if pixel84.shape != (len(pfinal514), 84) or pfinal514.shape[1] != 514:
            raise AssertionError("invalid feature schema")


class FakeIT:
    def __init__(self) -> None:
        self.image_inputs: list[float] = []
        self.table_inputs: list[float] = []

    def encode(
        self,
        *,
        image: torch.Tensor,
        table_values: torch.Tensor,
        table_mask: torch.Tensor,
        table_descriptor: torch.Tensor,
        image_available: torch.Tensor,
        table_available: torch.Tensor,
    ) -> SimpleNamespace:
        del table_mask, table_descriptor
        batch = len(image)
        image_features = torch.zeros((batch, 256), dtype=torch.float32, device=image.device)
        table_features = torch.zeros_like(image_features)
        image_features[:, 0] = image[:, 0, 0, 0]
        self.image_inputs.extend(image[:, 0, 0, 0].cpu().tolist())
        self.table_inputs.extend(table_values[:, 0, 0].cpu().tolist())
        return SimpleNamespace(
            image=SimpleNamespace(features=image_features, available=image_available.bool()),
            table=SimpleNamespace(features=table_features, available=table_available.bool()),
        )


class FakeModel:
    def __init__(self) -> None:
        self.it = FakeIT()


class PixelFeaturesTest(TestCase):
    def test_parity_metrics_separate_finite_error_from_nan_masks(self) -> None:
        from photoz.training.star_features import max_abs_difference, nan_mask_differences

        first = np.asarray([np.nan, 1.0, 2.0, np.nan])
        second = np.asarray([0.0, np.nan, 2.5, np.nan])
        self.assertEqual(max_abs_difference(first, second), 0.5)
        self.assertEqual(nan_mask_differences(first, second), 2)

    def test_pixel84_schema_and_invalid_image_shape(self) -> None:
        images = np.zeros((2, 12, 64, 64), dtype=np.float32)
        images[:, 4:8] = 1.0
        images[0, 8:12] = 1.0
        features, names = image_features(images, normalizer())
        self.assertEqual(features.shape, (2, 84))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names[0], "flux_asinh_VIS_r2")
        self.assertEqual(names[-1], "background_asinh_H")
        self.assertFalse(np.isinf(features).any())
        self.assertTrue(np.isnan(features[1]).any())
        with self.assertRaisesRegex(ValueError, "12x64x64"):
            image_features(images[:, :4], normalizer())


class StarFeatureBuilderTest(TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def write_packet(
        path: Path,
        ids: list[int],
        *,
        train: list[int] | None = None,
        valid: list[int] | None = None,
        test: list[int] | None = None,
    ) -> None:
        values = np.asarray(ids, dtype=np.int64)
        n = len(ids)
        images = np.zeros((n, 12, 64, 64), dtype=np.float32)
        images[:, 4:8] = 1.0
        images[:, 8:12] = 1.0
        images[:, 0, 0, 0] = np.asarray(
            [-value / 100 if value in STAR_IDS else value / 100 for value in ids],
            dtype=np.float32,
        )
        table_values = np.zeros((n, 14, 2), dtype=np.float32)
        table_values[:, 0, 0] = values
        with h5py.File(path, "w") as handle:
            handle["object_id"] = values
            handle["image"] = images
            handle["image_available"] = np.ones(n, dtype=np.bool_)
            handle["table_values"] = table_values
            handle["table_mask"] = np.ones((n, 14), dtype=np.bool_)
            handle["table_available"] = np.ones(n, dtype=np.bool_)
            if train is not None:
                handle["train_indices"] = np.asarray(train, dtype=np.int64)
                handle["valid_indices"] = np.asarray(valid, dtype=np.int64)
                handle["test_indices"] = np.asarray(test, dtype=np.int64)

    def write_recipe(self, parity_samples: int = 0) -> Path:
        root = self.root
        self.write_packet(root / "packet.h5", [10, 20, 30, 40], train=[0, 1], valid=[2], test=[3])
        self.write_packet(root / "cdfs.h5", [50, 60])
        self.write_packet(root / "ho.h5", [70, 80])
        self.write_packet(root / "eval.h5", [90, 100])
        (root / "baseline.json").write_text(json.dumps({"zval": {"ids": [80, 20, 50]}}))
        (root / "normalizers.json").write_text(json.dumps({"image": normalizer()}))
        (root / "state.pt").write_bytes(b"synthetic state")
        np.save(root / "descriptor.npy", np.zeros((14, 18), dtype=np.float32))
        bundle_ids = np.asarray([90, 10, 50], dtype=np.int64)
        pixel = np.full((3, 84), 7.0, dtype=np.float32)
        pfinal = np.full((3, 514), 0.25, dtype=np.float32)
        pfinal[:, 0] = [0.9, 0.1, -0.5]
        np.savez(root / "bundle.npz", object_id=bundle_ids, pixel84=pixel, pfinal514=pfinal)
        eval_sets = [{"name": "nb", "packet": "eval.h5"}, {"name": "ho", "packet": "ho.h5"}]
        eval_sets += [{"name": name, "packet": "eval.h5"} for name in EVAL_NAMES[1:]]
        config = {
            "model": "euclid_star_selection",
            "packet": "packet.h5",
            "cdfs_packet": "cdfs.h5",
            "ho_packet": "ho.h5",
            "eval_sets": eval_sets,
            "baseline_meta": "baseline.json",
            "normalizers": "normalizers.json",
            "pfinal_state": "state.pt",
            "table_descriptor": "descriptor.npy",
            "feature_bundles": ["bundle.npz"],
            "out_dir": "out",
            "device": "cpu",
            "parity_samples": parity_samples,
            "parity_feature_tolerance": None,
        }
        path = root / "recipe.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        return path

    def run_recipe(self, config: Path, model: FakeModel) -> None:
        with (
            patch("photoz.training.star_selection.Path.cwd", return_value=config.parent),
            patch("photoz.training.star_selection._load_classifier", return_value=FakeClassifier()),
            patch("photoz.training.star_selection._load_pfinal_model", return_value=model),
            patch("photoz.training.star_selection.configure_torch") as configure,
        ):
            run_build(config)
        configure.assert_called_once()

    def test_builder_uses_baseline_zval_native_h5_and_existing_bundle_priority(self) -> None:
        config = self.write_recipe()
        model = FakeModel()
        self.run_recipe(config, model)
        out = self.root / "out"
        with np.load(out / "features.npz", allow_pickle=False) as features:
            union = features["object_id"]
            prediction = features["prediction"]
            np.testing.assert_array_equal(union, [10, 20, 30, 50, 60, 70, 80, 40, 90, 100])
            expected_prediction = np.asarray(
                [0 if value in STAR_IDS else (2 if value / 100 > 0.15 else 1) for value in union]
            )
            expected_prediction[union == 10] = 1
            np.testing.assert_array_equal(prediction, expected_prediction)
            positions = {int(value): index for index, value in enumerate(union)}
            np.testing.assert_array_equal(features["pixel84"][positions[10]], np.full(84, 7.0))
            self.assertEqual(features["pfinal514"][positions[10], 1], 0.25)
            self.assertEqual(features["pfinal514"].dtype, np.float32)
            self.assertEqual(features["prediction"].dtype, np.int64)
        with np.load(out / "selection.npz", allow_pickle=False) as selection:
            self.assertEqual(set(selection.files), set(SELECTION_SETS))
            np.testing.assert_array_equal(selection["f_train"], [10])
            np.testing.assert_array_equal(selection["valid"], [30])
            np.testing.assert_array_equal(selection["cdfs"], [60])
            np.testing.assert_array_equal(selection["muse"], [80])
            np.testing.assert_array_equal(selection["hos"], [80])
            np.testing.assert_array_equal(selection["zval"], [80])
            np.testing.assert_array_equal(selection["north"], [40])
            np.testing.assert_array_equal(selection["nb"], [90])
            self.assertTrue(all(selection[name].dtype == np.int64 for name in SELECTION_SETS))
        computed_ids = {round(abs(value) * 100) for value in model.it.image_inputs}
        self.assertEqual(computed_ids, {20, 30, 40, 60, 70, 80, 100})
        self.assertTrue({20.0, 30.0, 40.0, 60.0, 70.0, 80.0, 100.0}.issubset(model.it.table_inputs))
        audit = json.loads((out / "audit.json").read_text())
        self.assertEqual(audit["policy"]["model_id"], "euclid_q1/fs_honest_classifier")
        self.assertEqual(audit["policy"]["release"], "v1")
        self.assertEqual(audit["counts"]["existing"], 3)
        self.assertEqual(audit["counts"]["computed"], 7)
        self.assertEqual(audit["counts"]["sets"]["f_train"]["removed"], 1)
        self.assertEqual(audit["counts"]["sets"]["zval"]["removed"], 2)
        for entry in (audit["outputs"]["selection"], audit["outputs"]["features"]):
            self.assertEqual(entry["sha256"], sha256_file(Path(entry["path"])))
        self.assertEqual(audit["parity"]["samples_per_packet"], 0)

    def test_parity_recomputes_existing_ids_per_packet(self) -> None:
        config = self.write_recipe(parity_samples=1)
        self.run_recipe(config, FakeModel())
        audit = json.loads((self.root / "out" / "audit.json").read_text())
        packets = audit["parity"]["packets"]
        self.assertEqual(sum(entry["samples"] for entry in packets.values()), 3)
        for entry in packets.values():
            self.assertLessEqual(entry["samples"], 1)
            self.assertIn("pixel84_max_abs_difference", entry)
            self.assertIn("pfinal514_max_abs_difference", entry)
            self.assertIn("prediction_disagreements", entry)
        self.assertEqual(sum(entry["prediction_disagreements"] for entry in packets.values()), 0)

    def test_duplicate_existing_bundle_ids_are_rejected(self) -> None:
        config = self.write_recipe()
        np.savez(
            self.root / "bundle.npz",
            object_id=np.asarray([10, 10], dtype=np.int64),
            pixel84=np.zeros((2, 84), dtype=np.float32),
            pfinal514=np.zeros((2, 514), dtype=np.float32),
        )
        with self.assertRaisesRegex(ValueError, "[Dd]uplicate"):
            self.run_recipe(config, FakeModel())

    def test_missing_zval_h5_coverage_is_rejected(self) -> None:
        config = self.write_recipe()
        (self.root / "baseline.json").write_text(
            json.dumps({"zval": {"ids": [80, 20, 50, 999]}})
        )
        with self.assertRaisesRegex(KeyError, "coverage"):
            self.run_recipe(config, FakeModel())

    def test_parity_rejects_classifier_disagreement(self) -> None:
        config = self.write_recipe(parity_samples=1)
        with np.load(self.root / "bundle.npz", allow_pickle=False) as bundle:
            values = {name: bundle[name] for name in bundle.files}
        values["pfinal514"][values["object_id"] == 10, 0] = -0.1
        np.savez(self.root / "bundle.npz", allow_pickle=False, **values)
        with self.assertRaisesRegex(RuntimeError, "parity"):
            self.run_recipe(config, FakeModel())

    def test_builder_replaces_partial_output_and_preserves_it(self) -> None:
        config = self.write_recipe()
        out = self.root / "out"
        out.mkdir()
        (out / "selection.npz").write_bytes(b"partial")
        self.run_recipe(config, FakeModel())
        with np.load(out / "selection.npz", allow_pickle=False) as selection:
            self.assertEqual(set(selection.files), set(SELECTION_SETS))
        self.assertTrue((out / "audit.json").exists())
        backups = list(self.root.glob("out.incomplete-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / "selection.npz").read_bytes(), b"partial")

    def test_pfinal_state_is_loaded_with_strict_weights(self) -> None:
        from photoz.training.star_features import _load_pfinal_model

        state = {"weight": torch.zeros(1)}
        with (
            patch("torch.load", return_value=state) as load,
            patch("photoz.models.nn.euclid_clip.ITNetwork"),
            patch("photoz.models.nn.euclid_clip.BinNet") as bin_net,
        ):
            model = bin_net.return_value
            model.to.return_value = model
            model.eval.return_value = model
            result = _load_pfinal_model(Path("state.pt"), torch.device("cpu"))
        self.assertIs(result, model)
        load.assert_called_once_with(Path("state.pt"), map_location="cpu", weights_only=True)
        model.load_state_dict.assert_called_once_with(state, strict=True)
        model.eval.assert_called_once_with()


if __name__ == "__main__":
    from unittest import main

    main()
