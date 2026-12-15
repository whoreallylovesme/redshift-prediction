from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd

MODEL_NAMES = ("convnext_tiny", "efficientnet_b0", "vit_tiny", "capsnet6ch")
SPLITS = ("B", "C", "D")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def independent_metrics(
    z_spec: npt.NDArray[np.float64], z_pred: npt.NDArray[np.float64]
) -> dict[str, float | int]:
    truth = np.asarray(z_spec, dtype=np.float64)
    prediction = np.asarray(z_pred, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 1 or not len(truth):
        raise ValueError("Aligned non-empty one-dimensional predictions required")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all() or (truth <= -1).any():
        raise ValueError("Finite predictions and z_spec > -1 required")
    delta = ((prediction - truth) / (1.0 + truth)).tolist()
    bias = statistics.median(delta)
    outlier_n = sum(abs(value) >= 0.15 for value in delta)
    return {
        "n": len(delta),
        "nmad": 1.4826 * statistics.median(abs(value - bias) for value in delta),
        "bias": bias,
        "outlier_n": outlier_n,
        "outlier_pct": 100.0 * outlier_n / len(delta),
    }


def _aligned(frame: pd.DataFrame, ids: npt.NDArray[np.int64]) -> pd.DataFrame:
    if frame["object_id"].duplicated().any():
        raise ValueError("Duplicate object_id in predictions or split IDs")
    indexed = frame.set_index("object_id")
    if not indexed.index.is_unique or set(indexed.index.astype(np.int64)) != set(ids.tolist()):
        raise ValueError("Prediction object_id cohort differs from source metadata")
    return indexed.loc[ids]


def _validate_identity(frame: pd.DataFrame, metadata: pd.DataFrame, split: str) -> None:
    required = {"object_id", "catalog_row", "split", "z_spec", "array_index"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing identity columns for {split}")
    ids = metadata["object_id"].to_numpy(dtype=np.int64)
    aligned = _aligned(frame, ids)
    if not np.array_equal(aligned["catalog_row"].to_numpy(), metadata["catalog_row"].to_numpy()):
        raise ValueError(f"catalog_row mismatch for {split}")
    if not np.array_equal(aligned["array_index"].to_numpy(), metadata["array_index"].to_numpy()):
        raise ValueError(f"array_index mismatch for {split}")
    if not (aligned["split"].astype(str) == split).all():
        raise ValueError(f"split marker mismatch for {split}")
    if not np.array_equal(
        aligned["z_spec"].to_numpy(dtype=np.float64), metadata["z_spec"].to_numpy(dtype=np.float64)
    ):
        raise ValueError(f"z_spec mismatch for {split}")


def _validate_run_closure(run: Path, a_metadata: pd.DataFrame) -> dict[str, Any]:
    fit = cast(dict[str, Any], json.loads((run / "fit_summary.json").read_text()))
    summary = cast(dict[str, Any], json.loads((run / "run_summary.json").read_text()))
    if fit.get("status") != "FIT_COMPLETE" or summary.get("status") != "COMPLETE":
        raise ValueError(f"Incomplete fit or run summary: {run}")
    normalizer = cast(dict[str, Any], json.loads((run / "normalizer.json").read_text()))
    if normalizer.get("train_only") is not True:
        raise ValueError(f"Normalizer is not marked train-only: {run}")
    weights = run / "weights/best_model.pt"
    weight_sha = _sha256(weights)
    if summary["weights"]["sha256"] != weight_sha:
        raise ValueError(f"Best-weight SHA mismatch: {run}")
    a_ids = pd.read_parquet(run / "A_split_ids.parquet")
    a_aligned = _aligned(a_ids, a_metadata["object_id"].to_numpy(dtype=np.int64))
    if set(a_aligned["role"].astype(str)) != {"train", "validation"}:
        raise ValueError(f"Unexpected A roles: {run}")
    role_counts = a_aligned["role"].value_counts().to_dict()
    if int(role_counts["train"]) != int(fit["train_rows"]) or int(role_counts["validation"]) != int(
        fit["validation_rows"]
    ):
        raise ValueError(f"A role counts differ from fit summary: {run}")
    return {
        "weight_sha256": weight_sha,
        "train_rows": int(role_counts["train"]),
        "validation_rows": int(role_counts["validation"]),
        "fit_status": fit["status"],
        "run_status": summary["status"],
    }


def _validate_saved_split_ids(run: Path, metadata: dict[str, pd.DataFrame]) -> None:
    frame = pd.read_parquet(run / "split_ids.parquet")
    for split in "ABCD":
        selected = frame[frame["split"].astype(str) == split].copy()
        _validate_identity(selected, metadata[split], split)
        expected_roles = {"train", "validation"} if split == "A" else {"evaluation"}
        if set(selected["role"].astype(str)) != expected_roles:
            raise ValueError(f"Unexpected saved roles for {run.name}/{split}")


def audit_outputs(output_root: Path, data_root: Path, audit_dir: Path) -> dict[str, Any]:
    output_root = output_root.resolve()
    data_root = data_root.resolve()
    if audit_dir.exists():
        raise FileExistsError(f"Refusing to overwrite audit: {audit_dir}")
    metadata = {
        split: pd.read_parquet(data_root / f"teddy_{split}_metadata.parquet") for split in "ABCD"
    }
    for split in "ABCD":
        receipt = cast(
            dict[str, Any], json.loads((data_root / f"teddy_{split}_receipt.json").read_text())
        )
        if receipt.get("status") != "COMPLETE" or int(receipt["rows"]) != len(metadata[split]):
            raise ValueError(f"Source split is incomplete: {split}")
    closures = {
        model: _validate_run_closure(output_root / model, metadata["A"]) for model in MODEL_NAMES
    }
    for model in MODEL_NAMES:
        _validate_saved_split_ids(output_root / model, metadata)
    per_model_rows: list[dict[str, Any]] = []
    common_rows: list[dict[str, Any]] = []
    split_audits: dict[str, Any] = {}
    max_replay_error = 0.0
    max_precision_error = 0.0
    for split in SPLITS:
        frames: dict[str, pd.DataFrame] = {}
        input_audits: dict[str, Any] = {}
        for model in MODEL_NAMES:
            path = output_root / model / "predictions" / f"teddy_{split}.parquet"
            frame = pd.read_parquet(path)
            _validate_identity(frame, metadata[split], split)
            result = independent_metrics(
                frame["z_spec"].to_numpy(dtype=np.float64),
                frame["z_pred"].to_numpy(dtype=np.float64),
            )
            runner_result = independent_metrics(
                frame["z_spec"].to_numpy(dtype=np.float32).astype(np.float64),
                frame["z_pred"].to_numpy(dtype=np.float64),
            )
            per_model_rows.append(
                {
                    "model": model,
                    "split": split,
                    **result,
                    "runner_nmad": runner_result["nmad"],
                    "runner_bias": runner_result["bias"],
                    "runner_outlier_n": runner_result["outlier_n"],
                    "runner_outlier_pct": runner_result["outlier_pct"],
                }
            )
            for key in ("nmad", "bias", "outlier_n", "outlier_pct"):
                max_precision_error = max(
                    max_precision_error, abs(float(result[key]) - float(runner_result[key]))
                )
            saved = pd.read_csv(output_root / model / "metrics.csv")
            selected = saved[(saved["model"] == model) & (saved["split"] == split)]
            if len(selected) != 1:
                raise ValueError(f"Saved metric row is absent or duplicated: {model}/{split}")
            row = selected.iloc[0]
            for key, saved_key in (
                ("n", "n"),
                ("nmad", "nmad_1_4826"),
                ("bias", "bias"),
                ("outlier_n", "outlier_count"),
                ("outlier_pct", "outlier_percent"),
            ):
                error = abs(float(runner_result[key]) - float(row[saved_key]))
                if not math.isfinite(error) or error > 1e-12:
                    raise ValueError(f"Independent metric mismatch: {model}/{split}/{key}")
                max_replay_error = max(max_replay_error, error)
            frames[model] = frame
            input_audits[model] = {
                "path": str(path),
                "sha256": _sha256(path),
                "rows": len(frame),
            }
        common: set[int] | None = None
        for frame in frames.values():
            ids = set(frame["object_id"].astype(np.int64))
            common = ids if common is None else common & ids
        if not common:
            raise ValueError(f"Empty common-ID cohort for {split}")
        ordered = np.asarray(sorted(common), dtype=np.int64)
        reference = _aligned(metadata[split], ordered)
        reference_z = reference["z_spec"].to_numpy(dtype=np.float64)
        for model, frame in frames.items():
            aligned = _aligned(frame, ordered)
            if not np.array_equal(aligned["z_spec"].to_numpy(dtype=np.float64), reference_z):
                raise ValueError(f"Common-ID z_spec mismatch: {model}/{split}")
            result = independent_metrics(reference_z, aligned["z_pred"].to_numpy(dtype=np.float64))
            common_rows.append({"model": model, "split": split, **result})
        split_audits[split] = {
            "common_n": len(ordered),
            "common_object_id_sha256": hashlib.sha256(ordered.tobytes()).hexdigest(),
            "inputs": input_audits,
        }
    audit_dir.mkdir(parents=True)
    pd.DataFrame(per_model_rows).to_csv(audit_dir / "per_model_metrics.csv", index=False)
    pd.DataFrame(common_rows).to_csv(audit_dir / "common_metrics.csv", index=False)
    report = {
        "status": "PASS",
        "models": list(MODEL_NAMES),
        "splits": split_audits,
        "per_model_rows": len(per_model_rows),
        "common_rows": len(common_rows),
        "max_metric_replay_abs_error": max_replay_error,
        "max_full_precision_vs_runner_abs_error": max_precision_error,
        "metric_definition": (
            "delta=(z_pred-z_spec)/(1+z_spec); "
            "NMAD=1.4826*median(abs(delta-median(delta))); "
            "bias=median(delta); outlier=abs(delta)>=0.15"
        ),
        "reported_z_spec_precision": "float64 values saved in prediction parquet",
        "runner_metric_replay": (
            "the fit runner cast B/C/D z_spec to float32; saved metrics.csv rows are "
            "reconciled against an independent replay with that same cast"
        ),
        "implementation": "independent Python statistics.median replay",
        "closures": closures,
    }
    (audit_dir / "independent_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--audit-dir", required=True, type=Path)
    args = parser.parse_args()
    report = audit_outputs(args.output_root, args.data_root, args.audit_dir)
    print(json.dumps({"status": report["status"], "rows": report["common_rows"]}))


if __name__ == "__main__":
    main()
