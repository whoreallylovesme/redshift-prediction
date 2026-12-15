from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

FEATURES = ["feat1", "feat2", "feat3", "feat4", "feat5"]
WEIGHTS_SHA = "2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736"
ModelFactory = Callable[..., Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_catalog(path: Path) -> pd.DataFrame:
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 12:
                raise ValueError(
                    "Expected id, five photometric columns, z_spec and feat1..feat5: "
                    f"{path}:{index + 1}"
                )
            rows[parts[0]] = {
                "object_id": parts[0],
                "catalog_row": index,
                "mag_r": float(parts[1]),
                "u-g": float(parts[2]),
                "g-r": float(parts[3]),
                "r-i": float(parts[4]),
                "i-z": float(parts[5]),
                "z_spec": float(parts[6]),
                **{name: float(parts[7 + offset]) for offset, name in enumerate(FEATURES)},
            }
    if not rows:
        raise ValueError(f"Empty catalogue {path}")
    frame = pd.DataFrame(rows.values()).sort_values("catalog_row").reset_index(drop=True)
    if frame.object_id.duplicated().any():
        raise ValueError(f"Unexpected duplicate catalogue rows in {path}")
    return frame


def compute_metrics(
    z_spec: npt.NDArray[np.float64], z_pred: npt.NDArray[np.float64]
) -> dict[str, float | int]:
    delta = (z_pred - z_spec) / (1.0 + z_spec)
    bias = float(np.median(delta))
    outlier_n = int(np.count_nonzero(np.abs(delta) >= 0.15))
    return {
        "n_objects": len(z_spec),
        "bias": bias,
        "nmad": 1.4826 * float(np.median(np.abs(delta - bias))),
        "outlier_fraction": float(np.mean(np.abs(delta) >= 0.15)),
        "outlier_percent": 100.0 * float(np.mean(np.abs(delta) >= 0.15)),
        "n_outliers": outlier_n,
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def run_tabpfn(
    *,
    dataset: str,
    data_root: Path,
    out_dir: Path,
    gpu_uuid: str,
    checkpoint: Path,
    expected_checkpoint_sha: str = WEIGHTS_SHA,
    model_factory: ModelFactory | None = None,
    require_cuda: bool = True,
    max_train_rows: int | None = None,
    max_eval_rows: int | None = None,
) -> list[dict[str, float | int | str]]:
    if dataset not in ("teddy", "happy"):
        raise ValueError("dataset must be teddy or happy")
    out_dir.mkdir(parents=True, exist_ok=False)
    if importlib.metadata.version("tabpfn") != "2.0.9":
        raise ValueError("The frozen TabPFN 2.0.9 recipe is required")
    if sha256_file(checkpoint) != expected_checkpoint_sha:
        raise ValueError("TabPFN checkpoint SHA-256 mismatch")
    if require_cuda:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Exactly one admitted CUDA device is required")
        properties = torch.cuda.get_device_properties(0)
        actual_uuid = str(properties.uuid)
        if actual_uuid.removeprefix("GPU-") != gpu_uuid.removeprefix("GPU-"):
            raise ValueError(f"Visible GPU UUID {actual_uuid} differs from admitted {gpu_uuid}")
        torch.cuda.set_per_process_memory_fraction(min(8 * 1024**3 / properties.total_memory, 0.5))
    torch.set_num_threads(2)
    prefix = dataset
    train_path = data_root / dataset.capitalize() / f"{prefix}_A"
    train = read_catalog(train_path)
    if max_train_rows is not None:
        train = train.iloc[:max_train_rows].copy()
    train_x = train[FEATURES].to_numpy(dtype=np.float64)
    train_z = np.log1p(train.z_spec.to_numpy(dtype=np.float64))
    if model_factory is None:
        from tabpfn import TabPFNRegressor

        model_factory = TabPFNRegressor
    model = model_factory(
        model_path=checkpoint,
        device="cuda" if require_cuda else "cpu",
        n_estimators=8,
        random_state=0,
        average_before_softmax=False,
        softmax_temperature=0.9,
        ignore_pretraining_limits=True,
        memory_saving_mode=2,
        n_jobs=2,
        inference_config={"SUBSAMPLE_SAMPLES": 50000},
    )
    started = time.monotonic()
    model.fit(train_x, train_z)
    write_json(
        out_dir / "fit_receipt.json",
        {
            "status": "COMPLETE",
            "dataset": dataset,
            "train_rows": len(train),
            "features": FEATURES,
            "train_catalog_sha256": sha256_file(train_path),
            "train_object_id_sha256": hashlib.sha256(
                train.object_id.to_numpy(dtype=str).tobytes()
            ).hexdigest(),
            "checkpoint_sha256": expected_checkpoint_sha,
            "source_sha256": sha256_file(Path(__file__)),
            "tabpfn_version": importlib.metadata.version("tabpfn"),
            "torch_version": torch.__version__,
            "gpu_uuid": gpu_uuid,
            "target": "median in log1p(z), then expm1",
            "n_estimators": 8,
            "random_state": 0,
            "average_before_softmax": False,
            "softmax_temperature": 0.9,
            "ignore_pretraining_limits": True,
            "memory_saving_mode": 2,
            "n_jobs": 2,
            "subsample_samples": 50000,
            "fit_seconds": time.monotonic() - started,
        },
    )
    metrics: list[dict[str, float | int | str]] = []
    for split in ("B", "C", "D"):
        catalog_path = data_root / dataset.capitalize() / f"{prefix}_{split}"
        evaluation = read_catalog(catalog_path)
        if max_eval_rows is not None:
            evaluation = evaluation.iloc[:max_eval_rows].copy()
        predictions: list[npt.NDArray[np.float64]] = []
        for begin in range(0, len(evaluation), 512):
            query = evaluation[FEATURES].to_numpy(dtype=np.float64)[begin : begin + 512]
            summary = model.predict(query, output_type="main")
            predictions.append(np.expm1(np.asarray(summary["median"], dtype=np.float64)))
        z_pred = np.concatenate(predictions)
        if not np.isfinite(z_pred).all():
            raise ValueError(f"Nonfinite predictions for {dataset}/{split}")
        output = evaluation[["object_id", "catalog_row", "z_spec"]].copy()
        output["split"] = split
        output["z_pred"] = z_pred
        prediction_path = out_dir / f"{split}_predictions.parquet"
        output.to_parquet(prediction_path, index=False)
        row: dict[str, float | int | str] = dict(
            compute_metrics(evaluation.z_spec.to_numpy(dtype=np.float64), z_pred)
        )
        row.update(
            {
                "dataset": dataset,
                "model": "tabpfn",
                "split": split,
                "cohort": "per_model",
                "prediction_sha256": sha256_file(prediction_path),
            }
        )
        metrics.append(row)
    pd.DataFrame(metrics).to_csv(out_dir / "metrics.csv", index=False)
    write_json(
        out_dir / "complete.json",
        {
            "status": "COMPLETE",
            "dataset": dataset,
            "rows": {row["split"]: row["n_objects"] for row in metrics},
            "seconds": time.monotonic() - started,
            "max_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if require_cuda else 0,
            "metrics_sha256": sha256_file(out_dir / "metrics.csv"),
        },
    )
    return metrics


def audit_tabpfn(
    out_dir: Path,
    data_root: Path,
    dataset: str,
    *,
    expected_source_sha: str | None = None,
    expected_checkpoint_sha: str = WEIGHTS_SHA,
) -> dict[str, Any]:
    if dataset not in ("teddy", "happy"):
        raise ValueError("dataset must be teddy or happy")
    metrics = pd.read_csv(out_dir / "metrics.csv").set_index("split")
    if set(metrics.index) != {"B", "C", "D"}:
        raise ValueError("Expected exactly three TabPFN metric rows for B, C and D")
    receipt = json.loads((out_dir / "fit_receipt.json").read_text(encoding="utf-8"))
    complete = json.loads((out_dir / "complete.json").read_text(encoding="utf-8"))
    if receipt["status"] != "COMPLETE" or complete["status"] != "COMPLETE":
        raise ValueError("TabPFN fit or completion receipt is incomplete")
    if receipt["dataset"] != dataset or complete["dataset"] != dataset:
        raise ValueError("TabPFN receipts refer to another dataset")
    train_path = data_root / dataset.capitalize() / f"{dataset}_A"
    if receipt["train_catalog_sha256"] != sha256_file(train_path):
        raise ValueError("TabPFN training catalogue changed")
    actual_source_sha = sha256_file(Path(__file__))
    if expected_source_sha is not None:
        actual_source_sha = expected_source_sha
    if receipt["source_sha256"] != actual_source_sha:
        raise ValueError("TabPFN source differs from the declared fitted snapshot")
    if receipt["checkpoint_sha256"] != expected_checkpoint_sha:
        raise ValueError("TabPFN checkpoint differs from the declared checkpoint")
    if receipt["train_object_id_sha256"] != hashlib.sha256(
        read_catalog(train_path).object_id.to_numpy(dtype=str).tobytes()
    ).hexdigest():
        raise ValueError("TabPFN training identities changed")
    if complete["metrics_sha256"] != sha256_file(out_dir / "metrics.csv"):
        raise ValueError("TabPFN metrics differ from the completion receipt")
    replay = []
    for split in ("B", "C", "D"):
        prediction_path = out_dir / f"{split}_predictions.parquet"
        frame = pd.read_parquet(prediction_path)
        expected = read_catalog(data_root / dataset.capitalize() / f"{dataset}_{split}")
        columns = ["object_id", "catalog_row", "split", "z_spec"]
        if not frame[columns].equals(expected.assign(split=split)[columns]):
            raise ValueError(f"TabPFN identity/reference mismatch for {dataset}/{split}")
        if not np.isfinite(frame.z_pred.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Nonfinite predictions in {out_dir}/{split}")
        saved = metrics.loc[split]
        if saved["prediction_sha256"] != sha256_file(prediction_path):
            raise ValueError(f"TabPFN prediction hash mismatch for {dataset}/{split}")
        replay.append(
            compute_metrics(
                frame.z_spec.to_numpy(dtype=np.float64), frame.z_pred.to_numpy(dtype=np.float64)
            )
        )
        if int(saved["n_objects"]) != len(frame) or int(saved["n_outliers"]) != int(
            replay[-1]["n_outliers"]
        ):
            raise ValueError(f"TabPFN count mismatch for {dataset}/{split}")
        for key in ("nmad", "bias", "outlier_fraction", "outlier_percent"):
            if not np.isclose(float(saved[key]), float(replay[-1][key]), rtol=0, atol=1e-12):
                raise ValueError(f"Metric replay mismatch for {dataset}/{split}/{key}")
    return {"status": "PASS", "rows": len(replay)}


def prepare(
    *,
    dataset: str,
    data_root: Path,
    out_dir: Path,
    gpu_uuid: str,
    checkpoint: Path | None = None,
    expected_checkpoint_sha: str = WEIGHTS_SHA,
    require_cuda: bool = True,
    audit_only: bool = False,
    expected_source_sha: str | None = None,
) -> Path:
    data_root, out_dir = Path(data_root), Path(out_dir)
    if audit_only:
        return audit_preparation(
            dataset=dataset,
            data_root=data_root,
            out_dir=out_dir,
            expected_source_sha=expected_source_sha,
            expected_checkpoint_sha=expected_checkpoint_sha,
        )
    resolved_checkpoint = (
        Path(checkpoint)
        if checkpoint is not None
        else Path.home() / ".cache/tabpfn/tabpfn-v2-regressor.ckpt"
    )
    run_tabpfn(
        dataset=dataset,
        data_root=data_root,
        out_dir=out_dir,
        gpu_uuid=gpu_uuid,
        checkpoint=resolved_checkpoint,
        expected_checkpoint_sha=expected_checkpoint_sha,
        require_cuda=require_cuda,
    )
    return audit_preparation(
        dataset=dataset,
        data_root=data_root,
        out_dir=out_dir,
        expected_checkpoint_sha=expected_checkpoint_sha,
    )


def audit_preparation(
    *,
    dataset: str,
    data_root: Path,
    out_dir: Path,
    expected_source_sha: str | None = None,
    expected_checkpoint_sha: str = WEIGHTS_SHA,
) -> Path:
    data_root, out_dir = Path(data_root), Path(out_dir)
    result = audit_tabpfn(
        out_dir,
        data_root,
        dataset,
        expected_source_sha=expected_source_sha,
        expected_checkpoint_sha=expected_checkpoint_sha,
    )
    write_json(out_dir / "audit.json", result)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fit", "audit"))
    parser.add_argument("--dataset", choices=("teddy", "happy"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path.home() / ".cache/tabpfn/tabpfn-v2-regressor.ckpt"
    )
    parser.add_argument("--max-train-rows", type=int)
    parser.add_argument("--max-eval-rows", type=int)
    parser.add_argument("--expected-source-sha")
    args = parser.parse_args()
    if args.command == "fit":
        rows = run_tabpfn(
            dataset=args.dataset,
            data_root=args.data_root,
            out_dir=args.out_dir,
            gpu_uuid=args.gpu_uuid,
            checkpoint=args.checkpoint,
            max_train_rows=args.max_train_rows,
            max_eval_rows=args.max_eval_rows,
        )
        print(json.dumps({"status": "COMPLETE", "rows": len(rows)}))
    else:
        print(
            json.dumps(
                audit_tabpfn(
                    args.out_dir,
                    args.data_root,
                    args.dataset,
                    expected_source_sha=args.expected_source_sha,
                )
            )
        )


if __name__ == "__main__":
    main()
