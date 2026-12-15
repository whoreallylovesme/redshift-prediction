from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lib.models.tabular.gam import GAMRegressor
from lib.models.tabular.llr import LocalLinearRegression

FEATURES = ["feat1", "feat2", "feat3", "feat4", "feat5"]
RAW_COLUMNS = [
    "object_id",
    "mag_r",
    "u-g",
    "g-r",
    "r-i",
    "i-z",
    "z_spec",
    *FEATURES,
]
TARGET = "z_spec"
DATASETS = {"teddy": ("Teddy", "teddy"), "happy": ("Happy", "happy")}
MODEL_NAMES = ["catboost", "rf", "mlp", "llr", "gam"]
TEST_SPLITS = ["B", "C", "D"]
CPU_THREADS = 8
SEED = 42
NMAD_FACTOR = 1.4826
OUTLIER_THRESHOLD = 0.15
PREDICTION_COLUMNS = ["object_id", "catalog_row", "split", "z_spec", "z_pred"]
THREAD_ENVIRONMENT = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_catalogue(path: Path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=RAW_COLUMNS,
        dtype={"object_id": "string"},
    )
    if frame.empty:
        raise ValueError(f"Empty catalogue: {path}")
    if frame["object_id"].isna().any() or not bool(
        frame["object_id"].str.fullmatch(r"[0-9]+").all()
    ):
        raise ValueError(f"Invalid object_id in {path}")
    z_specs = frame[TARGET].to_numpy(dtype=np.float64)
    if not bool(np.isfinite(z_specs).all()) or bool(np.any(z_specs == -1.0)):
        raise ValueError(f"Invalid z_spec in {path}")
    if bool(np.isinf(frame[FEATURES].to_numpy(dtype=np.float64)).any()):
        raise ValueError(f"Infinite feature in {path}")

    input_rows = len(frame)
    frame["catalog_row"] = np.arange(input_rows, dtype=np.int64)
    frame["split"] = split
    frame = frame.drop_duplicates(subset="object_id", keep="last").reset_index(drop=True)
    frame.attrs["input_rows"] = input_rows
    frame.attrs["duplicate_rows_removed"] = input_rows - len(frame)
    frame.attrs["source_path"] = str(path)
    return frame


def compute_metrics(
    z_spec: np.ndarray[Any, np.dtype[np.float64]],
    z_pred: np.ndarray[Any, np.dtype[np.float64]],
) -> dict[str, int | float]:
    if z_spec.shape != z_pred.shape or z_spec.ndim != 1 or len(z_spec) == 0:
        raise ValueError("Metrics require equally sized non-empty one-dimensional arrays")
    if not bool(np.isfinite(z_spec).all()) or not bool(np.isfinite(z_pred).all()):
        raise ValueError("Metrics require finite values")
    delta = (z_pred - z_spec) / (1.0 + z_spec)
    bias = float(np.median(delta))
    nmad = float(NMAD_FACTOR * np.median(np.abs(delta - bias)))
    outlier_mask = np.abs(delta) >= OUTLIER_THRESHOLD
    return {
        "n_objects": int(len(delta)),
        "bias": bias,
        "nmad": nmad,
        "outlier_fraction": float(np.mean(outlier_mask)),
        "outlier_percent": float(100.0 * np.mean(outlier_mask)),
        "n_outliers": int(np.count_nonzero(outlier_mask)),
    }


def make_estimator(name: str) -> Pipeline:
    if name == "catboost":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    CatBoostRegressor(
                        iterations=500,
                        depth=12,
                        learning_rate=0.05,
                        l2_leaf_reg=1,
                        loss_function="RMSE",
                        random_seed=SEED,
                        verbose=False,
                        allow_writing_files=False,
                        thread_count=CPU_THREADS,
                    ),
                ),
            ]
        )
    if name == "rf":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=500,
                        max_depth=9,
                        min_samples_leaf=3,
                        max_features="sqrt",
                        random_state=SEED,
                        n_jobs=CPU_THREADS,
                    ),
                ),
            ]
        )
    if name == "mlp":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16, 8),
                        activation="relu",
                        solver="adam",
                        alpha=1e-3,
                        learning_rate_init=1e-3,
                        max_iter=5000,
                        early_stopping=True,
                        validation_fraction=0.1,
                        n_iter_no_change=30,
                        random_state=SEED,
                    ),
                ),
            ]
        )
    if name == "llr":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LocalLinearRegression(k=1200)),
            ]
        )
    if name == "gam":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", GAMRegressor(n_splines=20, lam=1000.0, max_iter=200)),
            ]
        )
    raise ValueError(f"Unknown model: {name}")


def _environment() -> dict[str, Any]:
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "catboost",
        "pygam",
        "scipy",
        "joblib",
        "pyarrow",
    ]
    affinity = getattr(os, "sched_getaffinity", None)
    return {
        "captured_at": _utc_now(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {package: version(package) for package in packages},
        "thread_environment": {name: os.environ.get(name) for name in THREAD_ENVIRONMENT},
        "cpu_affinity_count": len(affinity(0)) if affinity is not None else None,
        "cpu_count": os.cpu_count(),
    }


def run_dataset(dataset: str, data_root: Path, runs_root: Path) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    dataset_dir = runs_root / dataset
    if dataset_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run scope: {dataset_dir}")
    dataset_dir.mkdir(parents=True, exist_ok=False)

    folder, prefix = DATASETS[dataset]
    catalogues = {
        split: load_catalogue(data_root / folder / f"{prefix}_{split}", split)
        for split in ("A", *TEST_SPLITS)
    }
    inputs = {
        split: {
            "path": str(catalogues[split].attrs["source_path"]),
            "sha256": _sha256(Path(str(catalogues[split].attrs["source_path"]))),
            "input_rows": int(catalogues[split].attrs["input_rows"]),
            "duplicate_rows_removed": int(catalogues[split].attrs["duplicate_rows_removed"]),
            "deduplicated_rows": len(catalogues[split]),
        }
        for split in ("A", *TEST_SPLITS)
    }
    config = {
        "schema": "TEDDY_HAPPY_FROZEN_TABULAR_RERUN_V1",
        "created_at": _utc_now(),
        "dataset": dataset,
        "training_split": "A",
        "evaluation_splits": TEST_SPLITS,
        "features": FEATURES,
        "target": TARGET,
        "seed": SEED,
        "cpu_threads_per_dataset": CPU_THREADS,
        "duplicate_policy": "last catalogue row wins; original zero-based catalog_row retained",
        "historical_entry_point": "python_sh/train_tabular_all.py",
        "historical_import_fixes": {
            "gam": "lib.models.gam.GAMRegressor",
            "llr": "lib.models.llr.LocalLinearRegression",
        },
        "benchmark_policy": "B/C/D historically exposed; frozen evaluation only, no tuning",
        "metrics": {
            "delta": "(z_pred-z_spec)/(1+z_spec)",
            "nmad": "1.4826*median(abs(delta-median(delta)))",
            "bias": "median(delta)",
            "outlier": "abs(delta)>=0.15",
        },
        "model_parameters": {
            name: make_estimator(name).named_steps["model"].get_params(deep=False)
            for name in MODEL_NAMES
        },
        "inputs": inputs,
        "command": sys.argv,
        "source_sha256": _sha256(Path(__file__).resolve()),
    }
    _write_json(dataset_dir / "config.json", config)
    _write_json(dataset_dir / "environment.json", _environment())

    random.seed(SEED)
    np.random.seed(SEED)
    train = catalogues["A"]
    x_train = train[FEATURES].to_numpy(dtype=np.float64)
    y_train = train[TARGET].to_numpy(dtype=np.float64)
    model_receipts: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_NAMES:
        model_dir = dataset_dir / model_name
        model_dir.mkdir(exist_ok=False)
        print(
            f"[{dataset}/{model_name}] fit A rows={len(train)} started={_utc_now()}",
            flush=True,
        )
        fit_started = time.perf_counter()
        estimator = make_estimator(model_name)
        estimator.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_started
        model_path = model_dir / "model.joblib"
        joblib.dump(estimator, model_path, compress=3)

        prediction_receipts: dict[str, dict[str, Any]] = {}
        for split in TEST_SPLITS:
            test = catalogues[split]
            predict_started = time.perf_counter()
            prediction = np.asarray(
                estimator.predict(test[FEATURES].to_numpy(dtype=np.float64)),
                dtype=np.float64,
            ).ravel()
            predict_seconds = time.perf_counter() - predict_started
            if len(prediction) != len(test) or not bool(np.isfinite(prediction).all()):
                raise ValueError(f"Invalid predictions for {dataset}/{model_name}/{split}")
            z_specs = test[TARGET].to_numpy(dtype=np.float64)
            metrics = compute_metrics(z_specs, prediction)
            output = test[["object_id", "catalog_row", "split"]].copy()
            output[TARGET] = z_specs
            output["z_pred"] = prediction
            prediction_path = model_dir / f"{split}_predictions.parquet"
            output.to_parquet(prediction_path, index=False)
            metric_payload = {
                "dataset": dataset,
                "model": model_name,
                "split": split,
                "cohort": "per_model",
                **metrics,
            }
            _write_json(model_dir / f"{split}_metrics.json", metric_payload)
            prediction_receipts[split] = {
                "n_objects": len(output),
                "prediction_seconds": predict_seconds,
                "prediction_path": str(prediction_path),
                "prediction_sha256": _sha256(prediction_path),
                "metrics": metric_payload,
            }
            print(
                f"[{dataset}/{model_name}/{split}] n={len(output)} "
                f"NMAD={metrics['nmad']:.9g} bias={metrics['bias']:.9g} "
                f"outlier={metrics['outlier_percent']:.6f}%",
                flush=True,
            )

        receipt = {
            "status": "COMPLETE",
            "dataset": dataset,
            "model": model_name,
            "n_train": len(train),
            "fit_seconds": fit_seconds,
            "model_path": str(model_path),
            "model_sha256": _sha256(model_path),
            "predictions": prediction_receipts,
            "completed_at": _utc_now(),
        }
        _write_json(model_dir / "fit_receipt.json", receipt)
        model_receipts[model_name] = receipt
        print(
            f"[{dataset}/{model_name}] complete fit_seconds={fit_seconds:.3f}",
            flush=True,
        )

    _write_json(
        dataset_dir / "run_complete.json",
        {
            "status": "PASS",
            "dataset": dataset,
            "models": MODEL_NAMES,
            "completed_model_count": len(model_receipts),
            "training_rows": len(train),
            "source_sha256": config["source_sha256"],
            "completed_at": _utc_now(),
        },
    )


def _audit_catalogue(path: Path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=RAW_COLUMNS,
        dtype={"object_id": "string"},
    )
    frame["catalog_row"] = np.arange(len(frame), dtype=np.int64)
    frame["split"] = split
    return frame.drop_duplicates("object_id", keep="last").reset_index(drop=True)


def _audit_scores(z_spec: np.ndarray, z_pred: np.ndarray) -> dict[str, int | float]:
    scaled_error = (z_pred - z_spec) / (1.0 + z_spec)
    centre = np.median(scaled_error)
    outliers = np.abs(scaled_error) >= 0.15
    return {
        "n_objects": int(scaled_error.size),
        "bias": float(centre),
        "nmad": float(1.4826 * np.median(np.abs(scaled_error - centre))),
        "outlier_fraction": float(np.count_nonzero(outliers) / scaled_error.size),
        "outlier_percent": float(100.0 * np.count_nonzero(outliers) / scaled_error.size),
        "n_outliers": int(np.count_nonzero(outliers)),
    }


def _join_prediction(catalogue: pd.DataFrame, prediction: pd.DataFrame) -> pd.DataFrame:
    missing_columns = set(PREDICTION_COLUMNS) - set(prediction.columns)
    if missing_columns:
        raise ValueError(f"Missing prediction columns: {sorted(missing_columns)}")
    if prediction["object_id"].isna().any() or prediction.duplicated("object_id").any():
        raise ValueError("Prediction object_id values must be non-null and unique")
    joined = catalogue[["object_id", "catalog_row", "split", TARGET]].merge(
        prediction[PREDICTION_COLUMNS],
        on="object_id",
        how="outer",
        suffixes=("_catalogue", "_prediction"),
        indicator=True,
        validate="one_to_one",
        sort=False,
    )
    if not bool((joined["_merge"] == "both").all()):
        raise ValueError("Prediction IDs do not equal the deduplicated catalogue IDs")
    if not bool((joined["catalog_row_catalogue"] == joined["catalog_row_prediction"]).all()):
        raise ValueError("catalog_row mismatch between predictions and raw catalogue")
    if not bool((joined["split_catalogue"] == joined["split_prediction"]).all()):
        raise ValueError("split mismatch between predictions and raw catalogue")
    if not bool(
        np.allclose(
            joined["z_spec_catalogue"].to_numpy(dtype=np.float64),
            joined["z_spec_prediction"].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=0.0,
        )
    ):
        raise ValueError("z_spec mismatch between predictions and raw catalogue")
    return joined


def _compare_saved_metrics(
    path: Path, audited: dict[str, int | float], comparisons: list[str]
) -> None:
    if not path.exists():
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    for key in ("n_objects", "n_outliers"):
        if int(saved[key]) != int(audited[key]):
            raise ValueError(f"Saved metric mismatch {path}: {key}")
    for key in ("bias", "nmad", "outlier_fraction", "outlier_percent"):
        if not math.isclose(float(saved[key]), float(audited[key]), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Saved metric mismatch {path}: {key}")
    comparisons.append(str(path))


def audit_all(data_root: Path, runs_root: Path, audit_dir: Path) -> None:
    if audit_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit scope: {audit_dir}")
    per_model_rows: list[dict[str, Any]] = []
    common_rows: list[dict[str, Any]] = []
    common_cohorts: dict[str, dict[str, Any]] = {}
    prediction_hashes: dict[str, str] = {}
    input_hashes: dict[str, str] = {}
    metric_comparisons: list[str] = []

    for dataset, (folder, prefix) in DATASETS.items():
        for split in TEST_SPLITS:
            catalogue_path = data_root / folder / f"{prefix}_{split}"
            catalogue = _audit_catalogue(catalogue_path, split)
            input_hashes[f"{dataset}_{split}"] = _sha256(catalogue_path)
            joined_by_model: dict[str, pd.DataFrame] = {}
            for model_name in MODEL_NAMES:
                model_dir = runs_root / dataset / model_name
                prediction_path = model_dir / f"{split}_predictions.parquet"
                prediction = pd.read_parquet(prediction_path)
                joined = _join_prediction(catalogue, prediction)
                joined_by_model[model_name] = joined
                scores = _audit_scores(
                    joined["z_spec_catalogue"].to_numpy(dtype=np.float64),
                    joined["z_pred"].to_numpy(dtype=np.float64),
                )
                row = {
                    "dataset": dataset,
                    "model": model_name,
                    "split": split,
                    "cohort": "per_model",
                    **scores,
                }
                per_model_rows.append(row)
                _compare_saved_metrics(
                    model_dir / f"{split}_metrics.json", scores, metric_comparisons
                )
                prediction_hashes[f"{dataset}_{model_name}_{split}"] = _sha256(prediction_path)

            common_ids = set.intersection(
                *(set(frame["object_id"]) for frame in joined_by_model.values())
            )
            ordered_ids = sorted(common_ids, key=int)
            cohort_key = f"{dataset}_{split}"
            common_cohorts[cohort_key] = {
                "n_objects": len(ordered_ids),
                "object_id_sha256": hashlib.sha256(
                    ("\n".join(ordered_ids) + "\n").encode("utf-8")
                ).hexdigest(),
            }
            for model_name, joined in joined_by_model.items():
                selected = joined[joined["object_id"].isin(common_ids)]
                scores = _audit_scores(
                    selected["z_spec_catalogue"].to_numpy(dtype=np.float64),
                    selected["z_pred"].to_numpy(dtype=np.float64),
                )
                common_rows.append(
                    {
                        "dataset": dataset,
                        "model": model_name,
                        "split": split,
                        "cohort": "common_ids_5_tabular_models",
                        **scores,
                    }
                )

    if len(per_model_rows) != 30 or len(common_rows) != 30:
        raise ValueError("Audit must produce exactly 30 per-model and 30 common-ID rows")
    audit_dir.mkdir(parents=True, exist_ok=False)
    per_model_frame = pd.DataFrame(per_model_rows)
    common_frame = pd.DataFrame(common_rows)
    per_model_frame.to_csv(audit_dir / "metrics_per_model.csv", index=False, float_format="%.17g")
    common_frame.to_csv(audit_dir / "metrics_common_ids.csv", index=False, float_format="%.17g")
    summary = {
        "schema": "TEDDY_HAPPY_INDEPENDENT_TABULAR_AUDIT_V1",
        "status": "PASS",
        "created_at": _utc_now(),
        "per_model_rows": len(per_model_rows),
        "common_id_rows": len(common_rows),
        "training_metric_files_compared": len(metric_comparisons),
        "common_cohorts": common_cohorts,
        "input_sha256": input_hashes,
        "prediction_sha256": prediction_hashes,
        "source_sha256": _sha256(Path(__file__).resolve()),
        "definitions": {
            "delta": "(z_pred-z_spec)/(1+z_spec)",
            "nmad": "1.4826*median(abs(delta-median(delta)))",
            "bias": "median(delta)",
            "outlier": "abs(delta)>=0.15",
            "duplicates": "last catalogue row wins",
        },
    }
    _write_json(audit_dir / "audit_summary.json", summary)
    print(per_model_frame.to_string(index=False), flush=True)
    print(f"Audit PASS: {len(per_model_rows)} per-model + {len(common_rows)} common-ID rows")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Fit all five frozen models for one dataset")
    fit.add_argument("--dataset", choices=DATASETS, required=True)
    fit.add_argument("--data-root", type=Path, required=True)
    fit.add_argument("--runs-root", type=Path, required=True)
    audit = commands.add_parser("audit", help="Independently recompute all saved metrics")
    audit.add_argument("--data-root", type=Path, required=True)
    audit.add_argument("--runs-root", type=Path, required=True)
    audit.add_argument("--audit-dir", type=Path, required=True)
    return parser


def main() -> int:
    arguments = _parser().parse_args()
    if arguments.command == "fit":
        run_dataset(arguments.dataset, arguments.data_root, arguments.runs_root)
    else:
        audit_all(arguments.data_root, arguments.runs_root, arguments.audit_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
