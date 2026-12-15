from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator

from lib.inference.frozen import predict
from lib.models.artifact_registry import (
    load_joblib,
    materialize_artifact,
    read_release_manifest,
)
from lib.utils.artifacts import verify_artifact_manifest

MODEL_ID = "euclid_q1/euclid_baselines"
RELEASE = "v1"
CPU_METHODS = ("catboost", "rf", "annz", "llr", "gam")
FEATURES = [f"feature_{index}" for index in range(39)]


class EuclidBaselineConfigTests(TestCase):
    def test_configs_use_the_existing_generic_inference(self) -> None:
        cpu = yaml.safe_load(Path("examples/configs/euclid_baselines.yaml").read_text())
        tabpfn = yaml.safe_load(Path("examples/configs/euclid_tabpfn.yaml").read_text())
        self.assertEqual(set(cpu["methods"]), set(CPU_METHODS))
        self.assertEqual(set(tabpfn["methods"]), {"tabpfn"})
        for config in (cpu, tabpfn):
            for method in config["methods"].values():
                self.assertEqual(method["model"], "lib.inference.frozen:predict")
                self.assertEqual(method["options"]["model_id"], MODEL_ID)
                self.assertEqual(method["options"]["release"], RELEASE)
        self.assertEqual(tabpfn["methods"]["tabpfn"]["resource"], "accelerator")

    def test_release_contains_all_variants_and_portable_shards(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE)
        self.assertEqual(manifest.loader, "joblib_sharded_v1")
        self.assertEqual(manifest.input.class_names, [])
        self.assertEqual(tuple(manifest.config["methods"]), (*CPU_METHODS, "tabpfn"))
        for role in manifest.weight_roles:
            self.assertLessEqual(manifest.artifacts[role].bytes, 20 * 1024**2)


class EuclidBaselineInferenceTests(TestCase):
    def test_cpu_variants_predict_from_an_ordinary_parquet(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "features.parquet"
            rng = np.random.default_rng(20261208)
            frame = pd.DataFrame(rng.normal(size=(2, 39)), columns=FEATURES)
            frame.insert(0, "object_id", np.array([10, 20], dtype=np.int64))
            frame.to_parquet(source, index=False)
            recipe = root / "recipe.yaml"
            recipe.write_text("name: smoke\n")
            for method in CPU_METHODS:
                with self.subTest(method=method):
                    out = root / method
                    result = predict(
                        recipe,
                        out,
                        model_id=MODEL_ID,
                        release=RELEASE,
                        variant=method,
                        source=source,
                        features=FEATURES,
                        id_column="object_id",
                    )
                    saved = pd.read_parquet(result)
                    self.assertEqual(saved.object_id.tolist(), [10, 20])
                    self.assertEqual(saved.y_pred.shape, (2,))
                    self.assertTrue(np.isfinite(saved.y_pred).all())
                    provenance = json.loads((out / "provenance.json").read_text())
                    self.assertEqual(provenance["variant"], method)
                    self.assertFalse(provenance["training_repeated"])
                    self.assertFalse(provenance["weight_optimization"])
                    verify_artifact_manifest(out)

    def test_shards_require_the_manifest_sequence(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE)
        original = manifest.weight_roles.copy()
        rf_roles = [role for role in original if role.startswith("rf_weights_")]
        self.assertEqual(
            manifest.config["assembled_artifacts"]["rf_weights"]["roles"], rf_roles
        )
        first, second = original.index(rf_roles[0]), original.index(rf_roles[1])
        variants = {"missing": original[:first] + original[first + 1 :]}
        duplicate = original.copy()
        duplicate.insert(first, rf_roles[0])
        variants["duplicate"] = duplicate
        reordered = original.copy()
        reordered[first], reordered[second] = reordered[second], reordered[first]
        variants["reordered"] = reordered
        for name, roles in variants.items():
            with self.subTest(name=name):
                manifest.weight_roles = roles
                with (
                    patch(
                        "lib.models.artifact_registry.read_release_manifest",
                        return_value=manifest,
                    ),
                    self.assertRaisesRegex(ValueError, "shard sequence"),
                ):
                    with materialize_artifact(MODEL_ID, RELEASE, "rf_weights"):
                        pass

    def test_assembled_digest_mismatch_prevents_deserialization(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE)
        manifest.config["assembled_artifacts"]["rf_weights"]["sha256"] = "0" * 64
        with (
            patch("lib.models.artifact_registry.read_release_manifest", return_value=manifest),
            patch("lib.models.artifact_registry.joblib.load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "assembled digest"):
                load_joblib(MODEL_ID, RELEASE, "rf_weights")
            load.assert_not_called()

    def test_cpu_variants_reject_nonfinite_features(self) -> None:
        model: BaseEstimator = load_joblib(MODEL_ID, RELEASE, "catboost_weights")
        for value in (np.nan, np.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Finite"):
                    model.predict(np.full((1, 39), value))

    def test_cpu_loader_rejects_incompatible_sklearn(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE)
        original_version = importlib.metadata.version

        def version(package: str) -> str:
            return "0.0" if package == "scikit-learn" else original_version(package)

        with (
            patch("lib.models.artifact_registry.read_release_manifest", return_value=manifest),
            patch("lib.models.artifact_registry.importlib.metadata.version", side_effect=version),
            patch("lib.models.artifact_registry.joblib.load") as load,
        ):
            with self.assertRaisesRegex(ValueError, "scikit-learn 1.8.0"):
                load_joblib(MODEL_ID, RELEASE, "catboost_weights")
            load.assert_not_called()

    def test_tabpfn_environment_accepts_cuda_build_suffix(self) -> None:
        from lib.models.tabular.tabpfn import TabPFNContextRegressor

        environment = read_release_manifest(MODEL_ID, RELEASE).config["tabpfn"]["environment"]

        def version(package: str) -> str:
            return "2.10.0+cu128" if package == "torch" else environment[package]

        with patch("lib.models.tabular.tabpfn.importlib.metadata.version", side_effect=version):
            TabPFNContextRegressor.validate_environment(environment)


if __name__ == "__main__":
    from unittest import main

    main()
