from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from lib.config import load_flow
from lib.metrics.classification import classification_metrics
from lib.report.task import scores
from lib.utils.artifacts import verify_artifact_manifest
from photoz.data.euclid_object_classifier import read_feature_bundle
from photoz.methods.euclid_object_classifier import predict
from photoz.models.euclid_object_classifier import CLASS_NAMES, EuclidObjectClassifier
from photoz.report import OBJECT_CLASSIFICATION
from runtime.pipeline import run_config


class EuclidObjectClassifierTest(TestCase):
    def test_frozen_predict_is_normalized_and_uses_class_order(self) -> None:
        model = EuclidObjectClassifier.load_frozen()
        rng = np.random.default_rng(7)
        pixel = rng.normal(size=(3, 84)).astype(np.float32)
        pfinal = rng.normal(size=(3, 514)).astype(np.float32)
        pixel[0, 0] = np.nan
        result = model.predict(pixel, pfinal)
        self.assertEqual(result.probabilities.shape, (3, 3))
        self.assertEqual(result.raw_probabilities.shape, (3, 3))
        self.assertTrue(np.isfinite(result.probabilities).all())
        np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_array_equal(result.prediction, result.probabilities.argmax(axis=1))
        predicted_names = [CLASS_NAMES[index] for index in result.prediction]
        self.assertEqual(predicted_names, list(result.class_names))

    def test_invalid_feature_shapes_and_infinity_are_rejected(self) -> None:
        model = EuclidObjectClassifier.load_frozen()
        with self.assertRaisesRegex(ValueError, "84"):
            model.predict(np.ones((1, 83), dtype=np.float32), np.ones((1, 514), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "finite"):
            model.predict(
                np.ones((1, 84), dtype=np.float32),
                np.full((1, 514), np.inf, dtype=np.float32),
            )

    def test_frozen_loader_rejects_incompatible_sklearn_version(self) -> None:
        with patch("photoz.models.euclid_object_classifier.sklearn.__version__", "0.0"):
            with self.assertRaisesRegex(ValueError, "scikit-learn"):
                EuclidObjectClassifier.load_frozen()

    def test_feature_bundle_aligns_shuffled_ids_and_rejects_missing(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "features.npz"
            pixel = np.zeros((2, 84), dtype=np.float32)
            pixel[:] = [[20, 21] + [0] * 82, [10, 11] + [0] * 82]
            pfinal = np.zeros((2, 514), dtype=np.float32)
            pfinal[:] = [[200, 201] + [0] * 512, [100, 101] + [0] * 512]
            np.savez(path, object_id=np.array([2, 1]), pixel84=pixel, pfinal514=pfinal)
            bundle = read_feature_bundle(path, object_ids=np.array([1, 2]))
            np.testing.assert_array_equal(bundle.object_id, [1, 2])
            np.testing.assert_array_equal(bundle.pixel84[:, :2], [[10, 11], [20, 21]])
            np.testing.assert_array_equal(bundle.pfinal514[:, :2], [[100, 101], [200, 201]])
            with self.assertRaisesRegex(KeyError, "coverage"):
                read_feature_bundle(path, object_ids=np.array([3]))

    def test_external_prediction_writes_parquet_provenance_and_manifest(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            features = root / "features.npz"
            rng = np.random.default_rng(11)
            np.savez(
                features,
                object_id=np.array([10, 20]),
                pixel84=rng.normal(size=(2, 84)).astype(np.float32),
                pfinal514=rng.normal(size=(2, 514)).astype(np.float32),
            )
            recipe = root / "recipe.yaml"
            recipe.write_text("name: smoke\n")
            out = root / "prediction"
            result = predict(recipe, out, features=features)
            self.assertEqual(result, out / "predictions.parquet")
            frame = pd.read_parquet(result)
            expected = {
                "object_id", "y_pred", "class_name",
                "prob_star", "prob_galaxy", "prob_qso",
                "raw_prob_star", "raw_prob_galaxy", "raw_prob_qso",
            }
            self.assertTrue(expected.issubset(frame.columns))
            np.testing.assert_allclose(
                frame[["prob_star", "prob_galaxy", "prob_qso"]].sum(axis=1), 1.0
            )
            provenance = json.loads((out / "provenance.json").read_text())
            self.assertEqual(provenance["model_id"], "euclid_q1/fs_honest_classifier")
            self.assertEqual(provenance["release"], "v1")
            verify_artifact_manifest(out)

    def test_metrics_and_report_task(self) -> None:
        probabilities = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
        labels = np.array([0, 1, 1])
        metrics = classification_metrics(probabilities, labels)
        self.assertEqual(metrics["n"], 3)
        self.assertEqual(metrics["confusion"], [[1, 0, 0], [0, 1, 1], [0, 0, 0]])
        truth = np.array([0, 1, 2])
        prediction = np.array([0, 1, 1])
        actual = scores(OBJECT_CLASSIFICATION, truth, prediction)
        self.assertEqual(actual["accuracy"], accuracy_score(truth, prediction))
        self.assertEqual(
            actual["balanced_accuracy"], balanced_accuracy_score(truth, prediction)
        )
        self.assertEqual(actual["macro_f1"], f1_score(truth, prediction, average="macro"))

    def test_external_pipeline_end_to_end(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(23)
            ids = np.array([10, 20, 30])
            np.savez(
                root / "features.npz",
                object_id=ids,
                pixel84=rng.normal(size=(3, 84)).astype(np.float32),
                pfinal514=rng.normal(size=(3, 514)).astype(np.float32),
            )
            pd.DataFrame({"object_id": ids, "target": [0, 1, 2]}).to_parquet(
                root / "reference.parquet", index=False
            )
            config = yaml.safe_load(
                Path("examples/configs/euclid_object_classifier.yaml").read_text()
            )
            config["output"] = str(root / "runs")
            method = config["methods"]["fs_fused_w05_v1"]
            method["options"]["features"] = str(root / "features.npz")
            method["report"]["reference"] = str(root / "reference.parquet")
            path = root / "flow.yaml"
            path.write_text(yaml.safe_dump(config))
            result = run_config(load_flow(path))
            self.assertTrue((result / "report.html").is_file())
            self.assertTrue((result / "methods" / "fs_fused_w05_v1" / "artifact.json").is_file())
            verify_artifact_manifest(result / "methods" / "fs_fused_w05_v1")
            metrics = pd.read_csv(result / "metrics.csv")
            self.assertIn("balanced_accuracy", metrics.columns)


if __name__ == "__main__":
    from unittest import main

    main()
