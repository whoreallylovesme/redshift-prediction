from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from lib.models.artifact_registry import load_joblib, read_release_manifest
from lib.utils.artifacts import sha256_file, write_artifact_manifest
from lib.workflow.data import code_version


def predict(
    config_path: Path,
    out_dir: Path,
    *,
    model_id: str,
    release: str,
    variant: str,
    source: Path | str,
    features: list[str],
    id_column: str,
    device: str | None = None,
) -> Path:
    source = Path(source)
    columns = [id_column, *features]
    if len(columns) != len(set(columns)) or not features:
        raise ValueError("Distinct ID and nonempty feature columns required")
    if source.suffix.lower() == ".csv":
        frame = pd.read_csv(source, usecols=columns)
    else:
        frame = pd.read_parquet(source, columns=columns)
    if frame.empty or frame[id_column].isna().any() or frame[id_column].duplicated().any():
        raise ValueError("Frozen inference requires nonempty unique object IDs")
    model: BaseEstimator = load_joblib(model_id, release, f"{variant}_weights")
    if device is not None:
        if not hasattr(model, "device"):
            raise ValueError(f"Variant {variant!r} has no device parameter")
        model.set_params(device=device)
    prediction = np.asarray(model.predict(frame[features]), dtype=np.float64)
    if prediction.shape != (len(frame),) or not np.isfinite(prediction).all():
        raise ValueError("Frozen model must return one finite prediction per object")
    out_dir.mkdir(parents=True, exist_ok=False)
    path = out_dir / "predictions.parquet"
    pd.DataFrame({id_column: frame[id_column], "y_pred": prediction}).to_parquet(
        path, index=False
    )
    manifest = read_release_manifest(model_id, release)
    role = f"{variant}_weights"
    roles = manifest.config["assembled_artifacts"].get(role, {}).get("roles", [role])
    provenance = {
        "model_id": model_id,
        "release": release,
        "variant": variant,
        "feature_schema": manifest.input.schema_,
        "model_sha256": {item: manifest.artifacts[item].sha256 for item in roles},
        "features_sha256": sha256_file(source),
        "recipe_sha256": sha256_file(config_path),
        "predictions_sha256": sha256_file(path),
        "evaluation_labels_read": False,
        "frozen_fs_context_labels_read": variant == "tabpfn",
        "weight_optimization": False,
        "training_repeated": False,
    }
    provenance_path = out_dir / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    write_artifact_manifest(
        out_dir,
        [path, provenance_path],
        method=f"frozen_{variant}",
        kind="external",
        estimator="lib.inference.frozen:predict",
        task="regression",
        code_sha256=code_version(["lib.inference.frozen", "lib.models.artifact_registry"]),
        dataset_sha256=sha256_file(source),
        features=features,
        id_column=id_column,
        target=None,
        config={"model_id": model_id, "release": release, "variant": variant},
    )
    return path
