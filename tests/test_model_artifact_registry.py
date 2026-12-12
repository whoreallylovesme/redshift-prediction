from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from sklearn.ensemble import HistGradientBoostingClassifier

from lib.models.artifact_registry import load_pickle, model_file, read_release_manifest

MODEL_ID = "euclid_q1/fs_honest_classifier"
RELEASE = "v1"
MODEL_SHA = "eda1a0d06db5bfd30f77246ba3ebd7e3898f4a3196afc999af11385a32667fc0"
CALIBRATOR_SHA = "94e4e56f88d247c03c30104256454ca0441da5c84394627aa8b0654040a93212"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ModelArtifactRegistryTest(TestCase):
    def test_frozen_release_has_verified_weights_and_calibrator(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE)
        self.assertEqual(manifest.loader, "sklearn_pickle")
        self.assertEqual(manifest.input.class_names, ["STAR", "GALAXY", "QSO"])
        with model_file(MODEL_ID, RELEASE, "calibrator") as path:
            self.assertEqual(digest(path), CALIBRATOR_SHA)
        model = load_pickle(MODEL_ID, RELEASE, expected_type=HistGradientBoostingClassifier)
        self.assertEqual(model.n_features_in_, 598)
        with model_file(MODEL_ID, RELEASE, "weights") as path:
            self.assertEqual(digest(path), MODEL_SHA)

    def test_tampered_file_is_rejected_before_deserialization(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "demo" / "v1"
            release.mkdir(parents=True)
            weights = release / "model.pkl"
            weights.write_bytes(b"model")
            manifest = {
                "format_version": 1,
                "model_id": "demo",
                "release": "v1",
                "task": "classification",
                "loader": "sklearn_pickle",
                "weight_roles": ["weights"],
                "artifacts": {
                    "weights": {
                        "path": "model.pkl",
                        "bytes": 5,
                        "sha256": digest(weights),
                    }
                },
                "input": {
                    "schema": "demo_v1",
                    "dtype": "float32",
                    "blocks": [{"name": "x", "n_features": 1}],
                    "class_names": ["A"],
                },
                "config": {},
                "environment": {},
                "provenance": {},
            }
            (release / "manifest.json").write_text(json.dumps(manifest))
            weights.write_bytes(b"yyyyy")
            with self.assertRaisesRegex(ValueError, "digest"):
                with model_file("demo", "v1", "weights", root=root):
                    pass
            with self.assertRaisesRegex(ValueError, "digest"):
                load_pickle("demo", "v1", expected_type=object, root=root)

    def test_release_identity_and_artifact_paths_are_validated(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "demo" / "v1"
            release.mkdir(parents=True)
            manifest = {
                "format_version": 1,
                "model_id": "other",
                "release": "v1",
                "task": "classification",
                "loader": "sklearn_pickle",
                "weight_roles": ["weights"],
                "artifacts": {
                    "weights": {"path": "../escape.pkl", "bytes": 0, "sha256": "0" * 64}
                },
                "input": {
                    "schema": "demo_v1",
                    "dtype": "float32",
                    "blocks": [{"name": "x", "n_features": 1}],
                    "class_names": ["A"],
                },
                "config": {},
                "environment": {},
                "provenance": {},
            }
            (release / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                read_release_manifest("demo", "v1", root=root)

    def test_unknown_loader_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            release = root / "demo" / "v1"
            release.mkdir(parents=True)
            weights = release / "model.pkl"
            weights.write_bytes(b"model")
            manifest = {
                "format_version": 1,
                "model_id": "demo",
                "release": "v1",
                "task": "classification",
                "loader": "unknown",
                "weight_roles": ["weights"],
                "artifacts": {
                    "weights": {"path": "model.pkl", "bytes": 5, "sha256": digest(weights)}
                },
                "input": {
                    "schema": "demo_v1",
                    "dtype": "float32",
                    "blocks": [{"name": "x", "n_features": 1}],
                    "class_names": ["A"],
                },
                "config": {},
                "environment": {},
                "provenance": {},
            }
            (release / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "loader"):
                load_pickle("demo", "v1", expected_type=object, root=root)


if __name__ == "__main__":
    from unittest import main

    main()
