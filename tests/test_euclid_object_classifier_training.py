from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd
import yaml

from lib.utils.artifacts import verify_artifact_manifest
from photoz.models.euclid_object_classifier import apply_calibration
from photoz.training.euclid_object_classifier import (
    class_weights,
    fit_calibrator,
    run_method,
    select_candidate,
)


class EuclidObjectClassifierTrainingTest(TestCase):
    def test_class_weights_and_selection_rule(self) -> None:
        labels = np.array([0, 0, 0, 1, 1, 2])
        np.testing.assert_allclose(class_weights(labels, 1.0), [2 / 3, 1, 2])
        records = {
            "b": {"mean_field_balanced_accuracy": 0.8, "nll": 0.4},
            "a": {"mean_field_balanced_accuracy": 0.8, "nll": 0.4},
            "c": {"mean_field_balanced_accuracy": 0.8, "nll": 0.5},
        }
        self.assertEqual(select_candidate(records), "a")

    def test_calibrator_is_bounded_and_normalized(self) -> None:
        probabilities = np.array(
            [[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1],
             [0.2, 0.7, 0.1], [0.1, 0.2, 0.7], [0.0, 0.1, 0.9]]
        )
        labels = np.array([0, 0, 1, 1, 2, 2])
        parameters = fit_calibrator(probabilities, labels)
        self.assertGreaterEqual(np.exp(parameters[0]), 0.25)
        self.assertLessEqual(np.exp(parameters[0]), 4.0)
        self.assertTrue(np.all(np.abs(parameters[1:]) <= 4.0))
        calibrated = apply_calibration(probabilities, parameters)
        self.assertTrue(np.isfinite(calibrated).all())
        np.testing.assert_allclose(calibrated.sum(axis=1), 1.0)

    def test_small_training_adapter_uses_only_train_validation_calibration(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cohort = root / "cohort"
            cohort.mkdir()
            ids: list[int] = []
            rng = np.random.default_rng(19)
            for role in ("train", "validation", "calibration"):
                role_ids = np.arange(len(ids), len(ids) + 60, dtype=np.int64)
                ids.extend(role_ids.tolist())
                target = np.arange(60) % 3
                field = np.where(np.arange(60) % 2 == 0, "F", "S")
                pd.DataFrame(
                    {
                        "object_id": role_ids,
                        "target": target,
                        "field": field,
                        "component": role_ids,
                        "source": "synthetic",
                        "role": role,
                    }
                ).to_parquet(cohort / f"{role}.parquet", index=False)
            (cohort / "test.parquet").write_text("test role must not be read")
            ids_array = np.asarray(ids, dtype=np.int64)
            target = ids_array % 3
            pixel = rng.normal(size=(len(ids_array), 84)).astype(np.float32)
            pixel[:, :3] += np.eye(3)[target].astype(np.float32) * 2.0
            pfinal = rng.normal(size=(len(ids_array), 514)).astype(np.float32)
            features = root / "features.npz"
            np.savez(features, object_id=ids_array, pixel84=pixel, pfinal514=pfinal)
            recipe = root / "train.yaml"
            recipe.write_text(
                yaml.safe_dump(
                    {
                        "cohort_dir": str(cohort),
                        "features": str(features),
                        "kinds": ["pixel"],
                        "class_weight_exponents": [0.0, 0.5],
                        "max_iter": 10,
                    }
                )
            )
            out = root / "trained"
            predictions = run_method(recipe, out)
            self.assertTrue(predictions.is_file())
            self.assertTrue((out / "model.pkl").is_file())
            self.assertTrue((out / "calibrator.json").is_file())
            report = json.loads((out / "train_report.json").read_text())
            self.assertEqual(len(report["candidates"]), 2)
            self.assertFalse(report["N_files_read"])
            self.assertFalse(report["test_target_read"])
            verify_artifact_manifest(out)
            frame = pd.read_parquet(predictions)
            self.assertEqual(len(frame), 60)
            self.assertIn("prob_qso", frame.columns)


if __name__ == "__main__":
    from unittest import main

    main()
