from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

MODEL_NAMES = ("convnext_tiny", "efficientnet_b0", "vit_tiny", "capsnet_6ch")
SPLIT_NAMES = ("B", "C", "D")
DEFAULT_DATA_ROOT = Path("datasets/happy_orig")
DEFAULT_OLD_CAPSNET_ROOT = Path("experiments/happy_capsnet_6ch_2026_12_10")
EXPECTED_COHORTS = {"A": 39579, "B": 39360, "C": 22747, "D": 47499}


def parse_attempt_overrides(values: Sequence[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for value in values:
        if value.count("=") != 1:
            raise ValueError(f"Attempt override must be MODEL=PHASE, found {value!r}")
        model, phase = value.split("=", 1)
        if model not in MODEL_NAMES:
            raise ValueError(f"Attempt override has unknown model {model!r}")
        if not phase or Path(phase).name != phase or phase in {".", ".."}:
            raise ValueError(f"Attempt phase must be a single non-empty path component: {phase!r}")
        overrides[model] = phase
    return overrides


@dataclass(frozen=True)
class CatalogRow:
    object_id: int
    catalog_row: int
    z_spec: float


@dataclass(frozen=True)
class Normalizer:
    mean: npt.NDArray[np.float32]
    std: npt.NDArray[np.float32]
    source: str
    train_n: int


@dataclass(frozen=True)
class MetricRow:
    split: str
    model: str
    n: int
    nmad: float
    bias: float
    outlier_count: int
    outlier_pct: float


class DatasetWithFiles(Protocol):
    files: list[Path]
    mean: npt.NDArray[np.floating[Any]]
    std: npt.NDArray[np.floating[Any]]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object, *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def read_json(path: Path) -> dict[str, Any]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object in {path}")
    return cast(dict[str, Any], value)


def prepare_run_directory(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing run path: {path}")
    path.mkdir(parents=True, exist_ok=False)


def read_catalog(path: Path) -> dict[str, CatalogRow]:
    catalog: dict[str, CatalogRow] = {}
    data_row = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 7:
                raise ValueError(f"Malformed catalog data row {data_row} in {path}")
            object_id = int(parts[0])
            z_spec = float(parts[6])
            if not np.isfinite(z_spec):
                raise ValueError(f"Non-finite z_spec at data row {data_row} in {path}")
            catalog[str(object_id)] = CatalogRow(object_id, data_row, z_spec)
            data_row += 1
    if not catalog:
        raise ValueError(f"Empty catalog: {path}")
    return catalog


def catalog_duplicate_details(path: Path) -> list[dict[str, object]]:
    occurrences: dict[str, list[tuple[int, float]]] = {}
    data_row = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            occurrences.setdefault(parts[0], []).append((data_row, float(parts[6])))
            data_row += 1
    return [
        {
            "object_id": int(object_id),
            "rows": [row for row, _z in values],
            "z_spec": [z for _row, z in values],
            "selected_row": values[-1][0],
            "selected_z_spec": values[-1][1],
        }
        for object_id, values in occurrences.items()
        if len(values) > 1
    ]


def matched_files(images_dir: Path, catalog: Mapping[str, CatalogRow]) -> list[Path]:
    paths = sorted(images_dir.glob("*.npz"))
    stems = [path.stem for path in paths]
    if len(stems) != len(set(stems)):
        raise ValueError(f"Duplicate NPZ object IDs in {images_dir}")
    return [path for path in paths if path.stem in catalog]


def split_frame(
    files: Sequence[Path], catalog: Mapping[str, CatalogRow], split: str
) -> pd.DataFrame:
    rows = [catalog[path.stem] for path in files]
    return pd.DataFrame(
        {
            "object_id": np.asarray([row.object_id for row in rows], dtype=np.int64),
            "catalog_row": np.asarray([row.catalog_row for row in rows], dtype=np.int64),
            "split": pd.Series([split] * len(rows), dtype="string"),
            "z_spec": np.asarray([row.z_spec for row in rows], dtype=np.float64),
        }
    )


def photoz_epoch_metrics(truth: pd.Series, prediction: npt.NDArray[np.float64]) -> dict[str, float]:
    from photoz.metrics import bias, nmad, outlier_percent

    return {
        "nmad": nmad(truth, prediction),
        "bias": bias(truth, prediction),
        "outlier_pct": outlier_percent(truth, prediction),
    }


def compute_metrics(
    z_spec: npt.NDArray[np.float64], z_pred: npt.NDArray[np.float64]
) -> dict[str, int | float]:
    if z_spec.shape != z_pred.shape or z_spec.ndim != 1 or len(z_spec) == 0:
        raise ValueError("z_spec and z_pred must be non-empty one-dimensional arrays of equal size")
    if not np.isfinite(z_spec).all() or not np.isfinite(z_pred).all():
        raise ValueError("Metrics require finite z_spec and z_pred")
    delta = (z_pred.astype(np.float64) - z_spec.astype(np.float64)) / (1.0 + z_spec)
    bias = float(np.median(delta))
    outlier_count = int(np.count_nonzero(np.abs(delta) >= 0.15))
    return {
        "n": len(delta),
        "nmad": float(1.4826 * np.median(np.abs(delta - bias))),
        "bias": bias,
        "outlier_count": outlier_count,
        "outlier_pct": float(100.0 * outlier_count / len(delta)),
    }


def independent_metrics(
    z_spec: npt.NDArray[np.float64], z_pred: npt.NDArray[np.float64]
) -> dict[str, int | float]:
    if len(z_spec) == 0 or len(z_spec) != len(z_pred):
        raise ValueError("Independent metrics require equal non-empty arrays")
    delta = [
        (float(pred) - float(true)) / (1.0 + float(true))
        for true, pred in zip(z_spec, z_pred, strict=True)
    ]
    median = statistics.median(delta)
    deviations = [abs(value - median) for value in delta]
    outliers = sum(abs(value) >= 0.15 for value in delta)
    return {
        "n": len(delta),
        "nmad": 1.4826 * statistics.median(deviations),
        "bias": median,
        "outlier_count": outliers,
        "outlier_pct": 100.0 * outliers / len(delta),
    }


def save_normalizer(
    path: Path,
    mean: npt.NDArray[np.floating[Any]],
    std: npt.NDArray[np.floating[Any]],
    *,
    source: str,
    train_n: int,
) -> None:
    mean32 = np.asarray(mean, dtype=np.float32)
    std32 = np.asarray(std, dtype=np.float32)
    if mean32.ndim != 1 or mean32.shape != std32.shape or len(mean32) == 0:
        raise ValueError("Normalizer mean/std must be equal non-empty channel vectors")
    if not np.isfinite(mean32).all() or not np.isfinite(std32).all() or (std32 <= 0).any():
        raise ValueError("Normalizer statistics must be finite with positive std")
    write_json(
        path,
        {
            "kind": "train_channel_zscore",
            "mean": mean32.tolist(),
            "std": std32.tolist(),
            "epsilon": 1e-8,
            "source": source,
            "train_n": train_n,
            "selection": "A train subset only; B/C/D never read",
        },
    )


def load_normalizer(path: Path, *, expected_sha256: str) -> Normalizer:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"normalizer SHA-256 mismatch: expected {expected_sha256}, found {actual}")
    payload = read_json(path)
    if payload.get("kind") != "train_channel_zscore":
        raise ValueError(f"Unexpected normalizer kind in {path}")
    mean = np.asarray(payload["mean"], dtype=np.float32)
    std = np.asarray(payload["std"], dtype=np.float32)
    if mean.shape != std.shape or mean.ndim != 1 or not np.isfinite(mean).all():
        raise ValueError(f"Invalid normalizer mean/std in {path}")
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError(f"Invalid normalizer std in {path}")
    return Normalizer(mean, std, str(payload["source"]), int(payload["train_n"]))


def save_fixed_capsnet_normalizer(path: Path, *, image_scale: float, train_n: int) -> None:
    write_json(
        path,
        {
            "kind": "fixed_capsnet_image_scale",
            "image_scale": image_scale,
            "source": "historical Dey2022 Happy recipe; no data-derived channel statistics",
            "train_n": train_n,
            "selection": "fixed before B/C/D evaluation",
        },
    )


def load_fixed_capsnet_normalizer(path: Path, *, expected_sha256: str) -> float:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"normalizer SHA-256 mismatch: expected {expected_sha256}, found {actual}")
    payload = read_json(path)
    if payload.get("kind") != "fixed_capsnet_image_scale":
        raise ValueError(f"Unexpected CapsNet normalizer kind in {path}")
    scale = float(payload["image_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid CapsNet image scale in {path}")
    return scale


def metric_row(split: str, model: str, values: Mapping[str, int | float]) -> MetricRow:
    return MetricRow(
        split=split,
        model=model,
        n=int(values["n"]),
        nmad=float(values["nmad"]),
        bias=float(values["bias"]),
        outlier_count=int(values["outlier_count"]),
        outlier_pct=float(values["outlier_pct"]),
    )


def common_id_metrics(
    predictions: Mapping[str, pd.DataFrame], split: str
) -> tuple[pd.DataFrame, list[MetricRow]]:
    if set(predictions) != set(MODEL_NAMES):
        raise ValueError(f"Expected exactly {MODEL_NAMES}, found {tuple(predictions)}")
    common_ids: set[int] | None = None
    for model, frame in predictions.items():
        if frame.object_id.duplicated().any():
            raise ValueError(f"duplicate object_id in {model} {split} predictions")
        ids = set(frame.object_id.astype(np.int64).tolist())
        common_ids = ids if common_ids is None else common_ids & ids
    ordered_ids = sorted(common_ids or set())
    common = pd.DataFrame({"object_id": np.asarray(ordered_ids, dtype=np.int64)})
    rows: list[MetricRow] = []
    reference_rows: npt.NDArray[np.int64] | None = None
    reference_z: npt.NDArray[np.float64] | None = None
    for model in MODEL_NAMES:
        frame = predictions[model]
        selected = frame.set_index("object_id").loc[ordered_ids]
        catalog_rows = selected.catalog_row.to_numpy(dtype=np.int64)
        z_spec = selected.z_spec.to_numpy(dtype=np.float64)
        if reference_rows is None:
            reference_rows = catalog_rows
            reference_z = z_spec
            common["catalog_row"] = catalog_rows
            common["split"] = split
            common["z_spec"] = z_spec
        else:
            assert reference_z is not None
            if not np.array_equal(reference_rows, catalog_rows) or not np.array_equal(
                reference_z, z_spec
            ):
                raise ValueError(f"Catalog identity mismatch for {model} on common {split} IDs")
        z_pred = selected.z_pred.to_numpy(dtype=np.float64)
        common[f"{model}__z_pred"] = z_pred
        rows.append(metric_row(split, model, independent_metrics(z_spec, z_pred)))
    return common, rows


def _dataset_files(dataset: object) -> list[Path]:
    files = getattr(dataset, "files", None)
    if not isinstance(files, list) or not all(isinstance(path, Path) for path in files):
        raise TypeError("Expected maintained dataset with a list[Path] files attribute")
    return files


def _dataset_normalizer(dataset: object) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    typed = cast(DatasetWithFiles, dataset)
    mean = np.asarray(typed.mean, dtype=np.float32)
    std = np.asarray(typed.std, dtype=np.float32)
    return mean, std


def _configure_torch_threads() -> None:
    import torch

    threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    if threads != 4:
        raise ValueError(f"This rerun requires OMP_NUM_THREADS=4, found {threads}")
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(threads)
    except RuntimeError as exc:
        if "cannot set number of interop threads" not in str(exc):
            raise


def _runtime_metadata(config_path: Path) -> dict[str, object]:
    return {
        "started_utc": utc_now(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "config": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "python": sys.version,
        "pid": os.getpid(),
        "cwd": str(Path.cwd()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "loader_workers": 4,
        "math_threads": 4,
    }


def _make_history_callback(path: Path) -> Any:
    import lightning as L
    import torch

    class HistoryCallback(L.Callback):
        def __init__(self) -> None:
            self.started = 0.0

        def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
            del trainer, pl_module
            self.started = time.monotonic()

        def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
            del pl_module
            if trainer.sanity_checking:
                return
            metrics: dict[str, float] = {}
            for key, value in trainer.callback_metrics.items():
                if isinstance(value, torch.Tensor):
                    metrics[key] = float(value.detach().cpu().item())
                else:
                    metrics[key] = float(value)
            record = {
                "epoch": int(trainer.current_epoch) + 1,
                "seconds": time.monotonic() - self.started,
                "learning_rates": [
                    float(group["lr"])
                    for optimizer in trainer.optimizers
                    for group in optimizer.param_groups
                ],
                "metrics": metrics,
            }
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
                handle.flush()
            print(
                f"[epoch {record['epoch']:02d}] "
                f"val_nmad={metrics.get('val/nmad', float('nan')):.8f} "
                f"val_loss={metrics.get('val/loss', float('nan')):.8f} "
                f"seconds={record['seconds']:.1f}",
                flush=True,
            )

    return HistoryCallback()


def _check_cuda_identity(expected_physical_index: int = 3) -> dict[str, object]:
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != str(expected_physical_index):
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES must be {expected_physical_index}, found {visible!r}"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU is required")
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(expected_physical_index),
            "--query-gpu=index,uuid,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    identity = result.stdout.strip()
    if not identity.startswith(f"{expected_physical_index}, GPU-"):
        raise RuntimeError(f"Unexpected GPU identity: {identity!r}")
    index, uuid, name, memory_mib = [part.strip() for part in identity.split(",", 3)]
    return {
        "physical_index": int(index),
        "uuid": uuid,
        "name": name,
        "memory_total_mib": int(memory_mib),
        "torch_name": torch.cuda.get_device_name(0),
    }


def _save_artifact_manifest(run_dir: Path) -> None:
    output = run_dir / "artifact_manifest.json"
    artifacts = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path == output or path.name == "run_complete.json":
            continue
        artifacts.append(
            {
                "path": str(path.relative_to(run_dir)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    write_json(output, {"artifacts": artifacts})


def _finish_run(run_dir: Path, metadata: Mapping[str, object]) -> None:
    _save_artifact_manifest(run_dir)
    complete = dict(metadata)
    complete.update({"status": "COMPLETE", "finished_utc": utc_now()})
    write_json(run_dir / "run_complete.json", complete)


def _expected_cohorts(raw: Mapping[str, Any]) -> dict[str, int]:
    rerun = raw.get("rerun", {})
    if isinstance(rerun, dict):
        values = rerun.get("expected_cohorts", EXPECTED_COHORTS)
    else:
        values = EXPECTED_COHORTS
    return {str(split): int(values[split]) for split in ("A", *SPLIT_NAMES)}


def _validate_cohort(
    split: str,
    files: Sequence[Path],
    raw_images_n: int,
    catalog: Mapping[str, CatalogRow],
    expected: Mapping[str, int],
    *,
    subsampled: bool,
) -> dict[str, int]:
    if not subsampled and len(files) != expected[split]:
        raise ValueError(
            f"Happy {split} cohort is {len(files)}, expected {expected[split]} "
            f"(raw NPZ={raw_images_n}, catalog IDs={len(catalog)})"
        )
    if len(files) == 0:
        raise ValueError(f"No labeled images for Happy {split}")
    return {
        "raw_npz_n": raw_images_n,
        "catalog_id_n": len(catalog),
        "labeled_image_specz_n": len(files),
    }


def run_generic(
    config_path: Path,
    run_dir: Path,
    *,
    max_samples: int | None,
    epochs: int | None,
    check_gpu: bool,
) -> None:
    import lightning as L
    import numpy as np
    import torch
    from lightning.pytorch.callbacks import ModelCheckpoint

    from lib.config import PytorchTrainConfig
    from lib.dataloaders.npz import PhotozDataset, get_npz_dataloaders
    from lib.train.regression import RegressionTask
    from lib.train.regression_lightning import RegressionModule, _extract_model_state
    from lib.train.utils import WeightedHuberLoss
    from lib.utils.estimator_loader import load_estimator
    from lib.utils.utils import pick_device

    prepare_run_directory(run_dir)
    metadata = _runtime_metadata(config_path)
    write_json(run_dir / "run_started.json", metadata)
    shutil.copy2(config_path, run_dir / "config.yaml")
    if check_gpu:
        gpu_identity = _check_cuda_identity()
        write_json(run_dir / "gpu_identity.json", gpu_identity)
    _configure_torch_threads()

    raw_value: object = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_value, dict):
        raise TypeError(f"Expected YAML mapping in {config_path}")
    raw = cast(dict[str, Any], raw_value)
    rerun_metadata = raw.pop("rerun", {})
    cfg = PytorchTrainConfig.model_validate(raw)
    if epochs is not None:
        cfg = cfg.model_copy(update={"epochs": epochs})
    required_workers = int(os.environ.get("TEDDY_HAPPY_RERUN_WORKERS", "4"))
    if cfg.num_workers != required_workers:
        raise ValueError(
            f"Rerun requires {required_workers} loader workers, got {cfg.num_workers}"
        )
    expected = _expected_cohorts({**raw, "rerun": rerun_metadata})
    data_dir = Path(cfg.data_dir)
    catalog_path = Path(cfg.catalog)
    catalog = read_catalog(catalog_path)
    raw_n = len(list(data_dir.glob("*.npz")))

    train_loader, val_loader = get_npz_dataloaders(
        data_dir=data_dir,
        catalog_path=catalog_path,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        train_ratio=cfg.train_ratio,
        seed=cfg.seed,
        max_samples=max_samples,
        weighted_sampling=cfg.weighted_sampling,
        crop_size=cfg.crop_size,
        out_size=cfg.out_size,
        physics_augment=cfg.physics_augment,
    )
    train_files = _dataset_files(train_loader.dataset)
    val_files = _dataset_files(val_loader.dataset)
    if max_samples is None:
        all_files = sorted([*train_files, *val_files], key=lambda path: path.name)
        expected_files = matched_files(data_dir, catalog)
        if [path.name for path in all_files] != [path.name for path in expected_files]:
            raise ValueError("Maintained loader cohort differs from exact catalog/NPZ intersection")
    cohort = _validate_cohort(
        "A", train_files + val_files, raw_n, catalog, expected, subsampled=max_samples is not None
    )
    split_ids = pd.concat(
        [split_frame(train_files, catalog, "train"), split_frame(val_files, catalog, "val")],
        ignore_index=True,
    )
    if split_ids.object_id.duplicated().any():
        raise ValueError("Train/validation object overlap in generic split")
    split_ids.to_parquet(run_dir / "split_ids.parquet", index=False)
    mean, std = _dataset_normalizer(train_loader.dataset)
    normalizer_path = run_dir / "normalizer.json"
    save_normalizer(
        normalizer_path,
        mean,
        std,
        source=f"{data_dir} A train files listed in split_ids.parquet",
        train_n=len(train_files),
    )
    normalizer_sha = sha256_file(normalizer_path)

    loaded = load_estimator(cfg.estimator, expected_type=torch.nn.Module)
    model = cast(torch.nn.Module, loaded)
    initial_path = run_dir / "initial_model.pt"
    torch.save(model.state_dict(), initial_path)
    initial_sha = sha256_file(initial_path)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    weights_dir = run_dir / "weights"
    weights_dir.mkdir()
    criterion = (
        WeightedHuberLoss(delta=0.1, alpha=cfg.target_weight_alpha)
        if cfg.target_weight_alpha > 0
        else torch.nn.HuberLoss(delta=0.1)
    )
    task = RegressionTask(
        criterion=criterion, epoch_metrics=photoz_epoch_metrics, monitor="val/nmad"
    )
    module = RegressionModule(cfg, model, task)
    checkpoint = ModelCheckpoint(
        dirpath=weights_dir,
        filename="best",
        monitor="val/nmad",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    history_path = run_dir / "history.jsonl"
    history_callback = _make_history_callback(history_path)
    trainer = L.Trainer(
        max_epochs=cfg.epochs,
        accelerator="mps" if pick_device("auto").type == "mps" else "auto",
        devices=1,
        callbacks=[checkpoint, history_callback],
        logger=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
        deterministic=False,
    )
    print(
        f"[generic] model={config_path.stem} A={cohort['labeled_image_specz_n']} "
        f"train={len(train_files)} val={len(val_files)} epochs={cfg.epochs}",
        flush=True,
    )
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    best_ckpt = weights_dir / "best.ckpt"
    last_ckpt = weights_dir / "last.ckpt"
    if not best_ckpt.is_file() or not last_ckpt.is_file():
        raise RuntimeError("Lightning fit ended without best.ckpt and last.ckpt")
    history_lines = history_path.read_text(encoding="utf-8").splitlines()
    if len(history_lines) != cfg.epochs:
        raise RuntimeError(f"History has {len(history_lines)} epochs, expected {cfg.epochs}")
    _extract_model_state(best_ckpt, run_dir / "best_model.pt")
    _extract_model_state(last_ckpt, run_dir / "last_model.pt")
    best_payload = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    if checkpoint.best_model_score is None:
        raise RuntimeError("ModelCheckpoint did not record a validation NMAD score")
    best_nmad = float(checkpoint.best_model_score.cpu().item())
    summary = {
        "architecture": config_path.stem,
        "epochs_completed": len(history_lines),
        "best_epoch": int(best_payload["epoch"]) + 1,
        "best_val_nmad": best_nmad,
        "parameters_total": sum(parameter.numel() for parameter in model.parameters()),
        "cohort": cohort,
        "train_n": len(train_files),
        "val_n": len(val_files),
        "normalizer_sha256": normalizer_sha,
        "initial_weights_sha256": initial_sha,
        "best_weights_sha256": sha256_file(run_dir / "best_model.pt"),
        "last_weights_sha256": sha256_file(run_dir / "last_model.pt"),
        "history_sha256": sha256_file(history_path),
        "torch_version": torch.__version__,
        "lightning_version": L.__version__,
    }
    write_json(run_dir / "training_summary.json", summary)

    device = pick_device("auto")
    loaded_inference = load_estimator(cfg.estimator, expected_type=torch.nn.Module)
    inference_model = cast(torch.nn.Module, loaded_inference)
    inference_model.load_state_dict(
        torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=True)
    )
    inference_model.to(device)
    inference_model.eval()
    normalizer = load_normalizer(normalizer_path, expected_sha256=normalizer_sha)
    metrics_by_split: dict[str, dict[str, int | float]] = {}
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir()
    for split in SPLIT_NAMES:
        split_catalog_path = catalog_path.with_name(f"happy_{split}")
        split_catalog = read_catalog(split_catalog_path)
        split_dir = data_dir.with_name(f"{split}_imgs")
        files = matched_files(split_dir, split_catalog)
        raw_split_n = len(list(split_dir.glob("*.npz")))
        _validate_cohort(
            split,
            files,
            raw_split_n,
            split_catalog,
            expected,
            subsampled=False,
        )
        labels = [split_catalog[path.stem].z_spec for path in files]
        dataset = PhotozDataset(
            files,
            labels,
            mean=normalizer.mean,
            std=normalizer.std,
            augment=False,
            in_channels=4,
            crop_size=cfg.crop_size,
            out_size=cfg.out_size,
            physics_augment=False,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        predictions: list[npt.NDArray[np.float64]] = []
        with torch.no_grad():
            for images, _labels in loader:
                output = inference_model(images.to(device, non_blocking=True))
                prediction = output[0] if isinstance(output, tuple) else output
                predictions.append(prediction.squeeze(-1).cpu().numpy().astype(np.float64))
        z_pred = np.concatenate(predictions)
        frame = split_frame(files, split_catalog, split)
        frame["z_pred"] = z_pred
        output_path = predictions_dir / f"happy_{split}.parquet"
        frame.to_parquet(output_path, index=False)
        metrics = compute_metrics(frame.z_spec.to_numpy(np.float64), z_pred)
        metrics_by_split[split] = metrics
        print(f"[infer] {split}: {metrics}", flush=True)
    write_json(run_dir / "metrics.json", metrics_by_split)
    _finish_run(run_dir, metadata)


def _capsnet_loaders(
    raw: Mapping[str, Any], cfg: Any, max_samples: int | None, *, labeled_only: bool
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    from torch.utils.data import DataLoader

    from lib.dataloaders.teddy_capsnet import get_teddy_capsnet_dataloaders

    return cast(
        tuple[DataLoader[Any], DataLoader[Any]],
        get_teddy_capsnet_dataloaders(
            images_dir=raw["images_dir"],
            catalog_path=raw["catalog_path"],
            gz1_parquet=raw["gz1_parquet"],
            batch_size=int(raw.get("batch_size", 256)),
            num_workers=int(raw.get("num_workers", 4)),
            train_ratio=float(raw.get("train_ratio", 0.85)),
            seed=cfg.seed,
            max_samples=max_samples,
            weighted_sampling=True if labeled_only else bool(raw.get("weighted_sampling", True)),
            crop_size=cfg.crop_size,
            in_channels=cfg.in_channels,
            image_scale=float(raw.get("image_scale", 10.0)),
            labeled_only=labeled_only,
        ),
    )


def run_capsnet(
    config_path: Path,
    run_dir: Path,
    *,
    max_samples: int | None,
    stage_a_epochs: int | None,
    stage_b_epochs: int | None,
    check_gpu: bool,
) -> None:
    import torch

    from lib.dataloaders.teddy_capsnet import TeddyCapsnetDataset, _build_morph_map
    from lib.models.nn.capsnet import CapsNet as Dey2022CapsNet
    from photoz.targets import logistic_to_z
    from photoz.training.capsnet_lightning import CapsNetModule, TrainConfig, run_staged

    prepare_run_directory(run_dir)
    metadata = _runtime_metadata(config_path)
    write_json(run_dir / "run_started.json", metadata)
    shutil.copy2(config_path, run_dir / "config.yaml")
    if check_gpu:
        write_json(run_dir / "gpu_identity.json", _check_cuda_identity())
    _configure_torch_threads()
    raw_value: object = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_value, dict):
        raise TypeError(f"Expected YAML mapping in {config_path}")
    raw = cast(dict[str, Any], raw_value)
    expected = _expected_cohorts(raw)
    if int(raw.get("num_workers", 4)) != 4:
        raise ValueError("Historical CapsNet rerun requires four loader workers")
    cfg = TrainConfig(
        out_dir=str(run_dir / "training"),
        in_channels=int(raw.get("in_channels", 6)),
        crop_size=int(raw.get("crop_size", 64)),
        stage_a_epochs=stage_a_epochs or int(raw.get("stage_a_epochs", 7)),
        stage_b_epochs=stage_b_epochs or int(raw.get("stage_b_epochs", 30)),
        lr=float(raw.get("lr", 5e-4)),
        decay_rate=float(raw.get("decay_rate", 0.95)),
        lam_recon=float(raw.get("lam_recon", 0.005)),
        lam_redshift=float(raw.get("lam_redshift", 1.0)),
        z_min=float(raw.get("z_min", 0.0)),
        z_max=float(raw.get("z_max", 1.5)),
        outlier_threshold=float(raw.get("outlier_threshold", 0.15)),
        seed=int(raw.get("seed", 200)),
        device=str(raw.get("device", "cuda")),
    )
    train_a, val_a = _capsnet_loaders(raw, cfg, max_samples, labeled_only=True)
    train_b, val_b = _capsnet_loaders(raw, cfg, max_samples, labeled_only=False)
    train_files = _dataset_files(train_b.dataset)
    val_files = _dataset_files(val_b.dataset)
    catalog_path = Path(str(raw["catalog_path"]))
    catalog = read_catalog(catalog_path)
    data_dir = Path(str(raw["images_dir"]))
    raw_n = len(list(data_dir.glob("*.npz")))
    if max_samples is None:
        all_files = sorted([*train_files, *val_files], key=lambda path: path.name)
        expected_files = matched_files(data_dir, catalog)
        if [path.name for path in all_files] != [path.name for path in expected_files]:
            raise ValueError("Historical CapsNet cohort differs from catalog/NPZ intersection")
    cohort = _validate_cohort(
        "A", train_files + val_files, raw_n, catalog, expected, subsampled=max_samples is not None
    )
    split_ids = pd.concat(
        [split_frame(train_files, catalog, "train"), split_frame(val_files, catalog, "val")],
        ignore_index=True,
    )
    split_ids.to_parquet(run_dir / "split_ids_stage_b.parquet", index=False)
    stage_a_ids = pd.concat(
        [
            split_frame(_dataset_files(train_a.dataset), catalog, "train"),
            split_frame(_dataset_files(val_a.dataset), catalog, "val"),
        ],
        ignore_index=True,
    )
    stage_a_ids.to_parquet(run_dir / "split_ids_stage_a.parquet", index=False)
    normalizer_path = run_dir / "normalizer.json"
    image_scale = float(raw.get("image_scale", 10.0))
    save_fixed_capsnet_normalizer(
        normalizer_path, image_scale=image_scale, train_n=len(train_files)
    )
    normalizer_sha = sha256_file(normalizer_path)
    print(
        f"[capsnet] A={cohort['labeled_image_specz_n']} train={len(train_files)} "
        f"val={len(val_files)} stage_A={cfg.stage_a_epochs} stage_B={cfg.stage_b_epochs}",
        flush=True,
    )
    run_staged(CapsNetModule(cfg), train_a, val_a, train_b, val_b, cfg)
    history_path = run_dir / "training" / "log.jsonl"
    records = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
    records_a = [record for record in records if record["stage"] == "A"]
    records_b = [record for record in records if record["stage"] == "B"]
    if len(records_a) != cfg.stage_a_epochs or len(records_b) != cfg.stage_b_epochs:
        raise RuntimeError(
            f"CapsNet completed A={len(records_a)}/{cfg.stage_a_epochs}, "
            f"B={len(records_b)}/{cfg.stage_b_epochs}"
        )
    best_weights = run_dir / "training" / "weights" / "stage_b_best.pt"
    if not best_weights.is_file():
        raise RuntimeError("CapsNet fit ended without stage_b_best.pt")
    best_record = min(records_b, key=lambda record: float(record["val"]["nmad"]))
    summary = {
        "architecture": "Dey2022CapsNet historical Happy 6ch",
        "stage_a_epochs_completed": len(records_a),
        "stage_b_epochs_completed": len(records_b),
        "best_stage_b_epoch": int(best_record["epoch"]),
        "best_val_nmad": float(best_record["val"]["nmad"]),
        "cohort": cohort,
        "morph_labeled_a_n": len(stage_a_ids),
        "train_n": len(train_files),
        "val_n": len(val_files),
        "normalizer_sha256": normalizer_sha,
        "best_weights_sha256": sha256_file(best_weights),
        "history_sha256": sha256_file(history_path),
        "torch_version": torch.__version__,
    }
    write_json(run_dir / "training_summary.json", summary)

    device = torch.device(cfg.device)
    model = Dey2022CapsNet(
        in_channels=cfg.in_channels,
        input_size=cfg.crop_size,
        num_class=2,
        dim_capsule=16,
        routings=3,
    ).to(device)
    model.load_state_dict(torch.load(best_weights, map_location=device, weights_only=True))
    model.eval()
    loaded_scale = load_fixed_capsnet_normalizer(normalizer_path, expected_sha256=normalizer_sha)
    if loaded_scale != image_scale:
        raise ValueError("CapsNet inference image_scale differs from training")
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir()
    metrics_by_split: dict[str, dict[str, int | float]] = {}
    for split in SPLIT_NAMES:
        split_catalog_path = catalog_path.with_name(f"happy_{split}")
        split_catalog = read_catalog(split_catalog_path)
        split_dir = data_dir.with_name(f"{split}_imgs")
        files = matched_files(split_dir, split_catalog)
        raw_split_n = len(list(split_dir.glob("*.npz")))
        _validate_cohort(split, files, raw_split_n, split_catalog, expected, subsampled=False)
        gz1_path = split_catalog_path.with_name(f"happy_{split}_gz1.parquet")
        morph_map = _build_morph_map(gz1_path)
        z_all = np.asarray([split_catalog[path.stem].z_spec for path in files], dtype=np.float32)
        morph_all = np.asarray(
            [morph_map.get(path.stem, float("nan")) for path in files], dtype=np.float32
        )
        dataset = TeddyCapsnetDataset(
            files,
            z_all,
            morph_all,
            in_channels=cfg.in_channels,
            crop_size=cfg.crop_size,
            image_scale=loaded_scale,
            augment=False,
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=int(raw.get("batch_size", 256)),
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )
        predictions: list[npt.NDArray[np.float64]] = []
        spiral_probabilities: list[npt.NDArray[np.float64]] = []
        with torch.no_grad():
            for images, _z, _morph in loader:
                z_logistic, probabilities, _reconstruction = model(
                    images.to(device, non_blocking=True), target_class=None
                )
                predictions.append(
                    logistic_to_z(z_logistic, cfg.z_min, cfg.z_max).cpu().numpy().astype(np.float64)
                )
                spiral_probabilities.append(probabilities[:, 1].cpu().numpy().astype(np.float64))
        z_pred = np.concatenate(predictions)
        frame = split_frame(files, split_catalog, split)
        frame["z_pred"] = z_pred
        frame["p_spiral"] = np.concatenate(spiral_probabilities)
        frame.to_parquet(predictions_dir / f"happy_{split}.parquet", index=False)
        metrics = compute_metrics(frame.z_spec.to_numpy(np.float64), z_pred)
        metrics_by_split[split] = metrics
        print(f"[infer] {split}: {metrics}", flush=True)
    write_json(run_dir / "metrics.json", metrics_by_split)
    _finish_run(run_dir, metadata)


def preflight(data_root: Path, output: Path) -> None:
    import numpy as np

    report: dict[str, Any] = {
        "status": "PASS",
        "created_utc": utc_now(),
        "data_root": str(data_root),
        "duplicate_policy": "last catalog data row wins; zero-based catalog_row excludes comments",
        "splits": {},
    }
    for split in ("A", *SPLIT_NAMES):
        catalog_path = data_root / f"happy_{split}"
        catalog = read_catalog(catalog_path)
        images_dir = data_root / f"{split}_imgs"
        raw_files = sorted(images_dir.glob("*.npz"))
        files = matched_files(images_dir, catalog)
        if len(files) != EXPECTED_COHORTS[split]:
            raise ValueError(f"Unexpected Happy {split} cohort: {len(files)}")
        with np.load(files[0]) as archive:
            image = archive["image"]
            shape = list(image.shape)
            dtype = str(image.dtype)
        report["splits"][split] = {
            "raw_npz_n": len(raw_files),
            "catalog_id_n": len(catalog),
            "labeled_image_specz_n": len(files),
            "duplicate_ids": catalog_duplicate_details(catalog_path),
            "sample_image_shape": shape,
            "sample_image_dtype": dtype,
        }
    write_json(output, report)


def _verify_artifacts(run_dir: Path) -> int:
    manifest = read_json(run_dir / "artifact_manifest.json")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise TypeError(f"Invalid artifact manifest in {run_dir}")
    for item_value in artifacts:
        if not isinstance(item_value, dict):
            raise TypeError(f"Invalid artifact entry in {run_dir}")
        item = cast(dict[str, Any], item_value)
        path = run_dir / str(item["path"])
        if path.stat().st_size != int(item["bytes"]) or sha256_file(path) != item["sha256"]:
            raise ValueError(f"Artifact hash/size mismatch: {path}")
    return len(artifacts)


def _verify_prediction_frame(
    frame: pd.DataFrame,
    split: str,
    data_root: Path,
) -> dict[str, int | float]:
    required = {"object_id", "catalog_row", "split", "z_spec", "z_pred"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing prediction columns for {split}: {required - set(frame.columns)}")
    if frame.object_id.dtype != np.dtype("int64"):
        raise TypeError(f"object_id must be exact int64 for {split}")
    if frame.object_id.duplicated().any():
        raise ValueError(f"duplicate object_id in {split}")
    if set(frame.split.astype(str)) != {split}:
        raise ValueError(f"Wrong split labels in {split}")
    catalog = read_catalog(data_root / f"happy_{split}")
    expected_files = matched_files(data_root / f"{split}_imgs", catalog)
    expected = split_frame(expected_files, catalog, split)
    if not np.array_equal(frame.object_id.to_numpy(), expected.object_id.to_numpy()):
        raise ValueError(
            f"Prediction IDs differ from last-row-wins catalog intersection for {split}"
        )
    if not np.array_equal(frame.catalog_row.to_numpy(), expected.catalog_row.to_numpy()):
        raise ValueError(f"catalog_row mismatch for {split}")
    z_error = float(
        np.max(np.abs(frame.z_spec.to_numpy(np.float64) - expected.z_spec.to_numpy(np.float64)))
    )
    if z_error != 0.0 or not np.isfinite(frame.z_pred.to_numpy(np.float64)).all():
        raise ValueError(f"z_spec mismatch or non-finite predictions for {split}")
    return {"catalog_z_spec_max_abs_error": z_error, "verified_ids": len(frame)}


def _write_metric_csv(path: Path, rows: Sequence[MetricRow]) -> None:
    frame = pd.DataFrame(
        [
            {
                "dataset": "happy",
                "split": row.split,
                "model": row.model,
                "n": row.n,
                "nmad": row.nmad,
                "outlier_count": row.outlier_count,
                "outlier_pct": row.outlier_pct,
                "bias": row.bias,
            }
            for row in rows
        ]
    )
    frame.to_csv(path, index=False)


def _capsnet_old_diagnostic(
    split: str,
    new: pd.DataFrame,
    old_root: Path,
    new_weights_sha: str,
) -> dict[str, object]:
    old_path = old_root / "predictions" / f"happy_{split}.parquet"
    old = pd.read_parquet(old_path)
    if old.objid.duplicated().any():
        raise ValueError(f"Duplicate old CapsNet IDs in {old_path}")
    joined = new.merge(
        old[["objid", "z_spec", "z_pred"]],
        left_on="object_id",
        right_on="objid",
        how="inner",
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )
    if len(joined) != len(new) or len(joined) != len(old):
        raise ValueError(
            f"Old/new CapsNet ID mismatch {split}: new={len(new)} "
            f"old={len(old)} shared={len(joined)}"
        )
    z_spec = joined.z_spec_new.to_numpy(np.float64)
    new_pred = joined.z_pred_new.to_numpy(np.float64)
    old_pred = joined.z_pred_old.to_numpy(np.float64)
    old_weights = old_root / "training" / "weights" / "stage_b_best.pt"
    return {
        "split": split,
        "shared_n": len(joined),
        "z_spec_max_abs_difference_float32_storage": float(
            np.max(np.abs(z_spec - joined.z_spec_old.to_numpy(np.float64)))
        ),
        "prediction_pearson": float(np.corrcoef(new_pred, old_pred)[0, 1]),
        "prediction_mae": float(np.mean(np.abs(new_pred - old_pred))),
        "prediction_median_abs_difference": float(np.median(np.abs(new_pred - old_pred))),
        "prediction_max_abs_difference": float(np.max(np.abs(new_pred - old_pred))),
        "prediction_bitwise_equal_fraction": float(np.mean(new_pred == old_pred)),
        "new": independent_metrics(z_spec, new_pred),
        "old": independent_metrics(z_spec, old_pred),
        "new_weights_sha256": new_weights_sha,
        "old_weights_sha256": sha256_file(old_weights),
    }


def audit(
    scope: Path,
    output_dir: Path,
    data_root: Path,
    old_capsnet_root: Path,
    attempt_overrides: Mapping[str, str] | None = None,
) -> None:
    prepare_run_directory(output_dir)
    overrides = dict(attempt_overrides or {})
    if not set(overrides).issubset(MODEL_NAMES):
        raise ValueError(f"Unknown models in audit attempt overrides: {tuple(overrides)}")
    per_model_rows: list[MetricRow] = []
    common_rows: list[MetricRow] = []
    run_audits: dict[str, Any] = {}
    predictions_by_split: dict[str, dict[str, pd.DataFrame]] = {split: {} for split in SPLIT_NAMES}
    for model in MODEL_NAMES:
        attempt = overrides.get(model, model)
        run_dir = scope / attempt
        receipt = read_json(scope / "receipts" / f"{attempt}.json")
        if int(receipt["child_exit_code"]) != 0 or int(receipt["owner_exit_code"]) != 0:
            raise ValueError(f"Terminal receipt is not 0/0 for {model}: {receipt}")
        complete = read_json(run_dir / "run_complete.json")
        if complete.get("status") != "COMPLETE":
            raise ValueError(f"Missing COMPLETE marker for {model}")
        artifact_n = _verify_artifacts(run_dir)
        saved_metrics = read_json(run_dir / "metrics.json")
        model_audit: dict[str, Any] = {
            "attempt": attempt,
            "artifact_files_verified": artifact_n,
            "script_sha256": complete["script_sha256"],
            "config_sha256": complete["config_sha256"],
            "terminal_receipt": receipt,
            "splits": {},
        }
        for split in SPLIT_NAMES:
            frame = pd.read_parquet(run_dir / "predictions" / f"happy_{split}.parquet")
            identity = _verify_prediction_frame(frame, split, data_root)
            values = independent_metrics(
                frame.z_spec.to_numpy(np.float64), frame.z_pred.to_numpy(np.float64)
            )
            row = metric_row(split, model, values)
            per_model_rows.append(row)
            saved = saved_metrics[split]
            for key in ("nmad", "bias", "outlier_pct"):
                if not np.isclose(float(saved[key]), float(values[key]), rtol=0, atol=1e-12):
                    raise ValueError(f"Independent {key} mismatch for {model} {split}")
            model_audit["splits"][split] = {**identity, **values}
            predictions_by_split[split][model] = frame
        run_audits[model] = model_audit

    for split in SPLIT_NAMES:
        common, rows = common_id_metrics(predictions_by_split[split], split)
        if len(common) != EXPECTED_COHORTS[split]:
            raise ValueError(f"Four-model common cohort differs from full {split}: {len(common)}")
        common.to_parquet(output_dir / f"common_ids_{split}.parquet", index=False)
        common_rows.extend(rows)

    diagnostics = []
    caps_run_dir = scope / overrides.get("capsnet_6ch", "capsnet_6ch")
    caps_summary = read_json(caps_run_dir / "training_summary.json")
    for split in SPLIT_NAMES:
        diagnostics.append(
            _capsnet_old_diagnostic(
                split,
                predictions_by_split[split]["capsnet_6ch"],
                old_capsnet_root,
                str(caps_summary["best_weights_sha256"]),
            )
        )
    _write_metric_csv(output_dir / "per_model_metrics.csv", per_model_rows)
    _write_metric_csv(output_dir / "common_id_metrics.csv", common_rows)
    write_json(output_dir / "capsnet_old_diagnostic.json", {"splits": diagnostics})
    summary = {
        "status": "PASS",
        "created_utc": utc_now(),
        "metric_definition": (
            "delta=(z_pred-z_spec)/(1+z_spec); "
            "NMAD=1.4826*median(abs(delta-median(delta))); "
            "outlier=abs(delta)>=0.15; bias=median(delta)"
        ),
        "duplicate_policy": "last catalog data row wins; no prediction-proximity selection",
        "independent_recheck": "statistics.median over float-valued per-object delta lists",
        "expected_cohorts": EXPECTED_COHORTS,
        "models": run_audits,
        "per_model_rows": len(per_model_rows),
        "common_id_rows": len(common_rows),
        "common_id_cohorts": {split: EXPECTED_COHORTS[split] for split in SPLIT_NAMES},
        "capsnet_old_diagnostic": diagnostics,
    }
    write_json(output_dir / "audit.json", summary)
    write_json(output_dir / "audit_complete.json", {"status": "PASS", "finished_utc": utc_now()})


def run_from_config(
    config_path: Path,
    run_dir: Path,
    *,
    max_samples: int | None,
    epochs: int | None,
    stage_a_epochs: int | None,
    stage_b_epochs: int | None,
    check_gpu: bool,
) -> None:
    raw: object = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected YAML mapping in {config_path}")
    model_type = raw.get("model_type")
    if model_type == "lightning":
        run_generic(
            config_path,
            run_dir,
            max_samples=max_samples,
            epochs=epochs,
            check_gpu=check_gpu,
        )
    elif model_type == "capsnet_dey":
        run_capsnet(
            config_path,
            run_dir,
            max_samples=max_samples,
            stage_a_epochs=stage_a_epochs,
            stage_b_epochs=stage_b_epochs,
            check_gpu=check_gpu,
        )
    else:
        raise ValueError(f"Unsupported model_type for Happy rerun: {model_type!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", type=Path, required=True)
    run_parser.add_argument("--run-dir", type=Path, required=True)
    run_parser.add_argument("--max-samples", type=int)
    run_parser.add_argument("--epochs", type=int)
    run_parser.add_argument("--stage-a-epochs", type=int)
    run_parser.add_argument("--stage-b-epochs", type=int)
    run_parser.add_argument("--skip-gpu-check", action="store_true")
    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    preflight_parser.add_argument("--output", type=Path, required=True)
    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("--scope", type=Path, required=True)
    audit_parser.add_argument("--output-dir", type=Path, required=True)
    audit_parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    audit_parser.add_argument("--old-capsnet-root", type=Path, default=DEFAULT_OLD_CAPSNET_ROOT)
    audit_parser.add_argument(
        "--attempt",
        action="append",
        default=[],
        metavar="MODEL=PHASE",
        help="Use a preserved retry phase for a model; may be repeated.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        run_from_config(
            args.config,
            args.run_dir,
            max_samples=args.max_samples,
            epochs=args.epochs,
            stage_a_epochs=args.stage_a_epochs,
            stage_b_epochs=args.stage_b_epochs,
            check_gpu=not args.skip_gpu_check,
        )
    elif args.command == "preflight":
        preflight(args.data_root, args.output)
    elif args.command == "audit":
        audit(
            args.scope,
            args.output_dir,
            args.data_root,
            args.old_capsnet_root,
            parse_attempt_overrides(args.attempt),
        )
    else:
        raise ValueError(f"Unknown command: {args.command}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
