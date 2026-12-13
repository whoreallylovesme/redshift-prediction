from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from lib.models.artifact_registry import read_release_manifest
from lib.utils.artifacts import sha256_file, write_artifact_manifest
from lib.workflow.data import code_version
from photoz.data.euclid_object_classifier import read_feature_bundle
from photoz.models.euclid_object_classifier import (
    CLASS_NAMES,
    MODEL_ID,
    RELEASE,
    EuclidObjectClassifier,
)


def predict(
    config_path: Path,
    out_dir: Path,
    *,
    features: Path | str,
    model_id: str = MODEL_ID,
    release: str = RELEASE,
) -> Path:
    features = Path(features)
    out_dir.mkdir(parents=True, exist_ok=False)
    bundle = read_feature_bundle(features)
    classifier = EuclidObjectClassifier.load_frozen(model_id, release)
    result = classifier.predict(bundle.pixel84, bundle.pfinal514)
    frame = pd.DataFrame(
        {
            "object_id": bundle.object_id,
            "y_pred": result.prediction,
            "class_name": result.class_names,
            "raw_prob_star": result.raw_probabilities[:, 0],
            "raw_prob_galaxy": result.raw_probabilities[:, 1],
            "raw_prob_qso": result.raw_probabilities[:, 2],
            "prob_star": result.probabilities[:, 0],
            "prob_galaxy": result.probabilities[:, 1],
            "prob_qso": result.probabilities[:, 2],
        }
    )
    path = out_dir / "predictions.parquet"
    frame.to_parquet(path, index=False)
    manifest = read_release_manifest(model_id, release)
    provenance = {
        "model_id": model_id,
        "release": release,
        "class_names": list(CLASS_NAMES),
        "feature_schema": manifest.input.schema_,
        "model_sha256": manifest.artifacts["weights"].sha256,
        "calibrator_sha256": manifest.artifacts["calibrator"].sha256,
        "features_sha256": sha256_file(features),
        "recipe_sha256": sha256_file(config_path),
        "predictions_sha256": sha256_file(path),
        "labels_read": False,
    }
    provenance_path = out_dir / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    write_artifact_manifest(
        out_dir,
        [path, provenance_path],
        method="euclid_object_classifier",
        kind="external",
        estimator="photoz.methods.euclid_object_classifier:predict",
        task="object_classification",
        code_sha256=code_version(
            ["photoz.methods.euclid_object_classifier", "lib.models.artifact_registry"]
        ),
        dataset_sha256=sha256_file(features),
        features=["pixel84", "pfinal514"],
        id_column="object_id",
        target=None,
        config={"model_id": model_id, "release": release},
    )
    return path
