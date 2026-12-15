from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

FEATURE_NAMES = ("feat1", "feat2", "feat3", "feat4", "feat5")


def ids_digest(ids: np.ndarray) -> str:
    values = np.ascontiguousarray(np.asarray(ids, dtype=np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


@dataclass
class Manifest:
    split: str
    ids: np.ndarray
    image_paths: list[str]
    table: np.ndarray
    z: np.ndarray | None
    input_image_side: int
    image_indices: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.ids = np.asarray(self.ids, dtype=np.int64)
        self.table = np.asarray(self.table, dtype=np.float64)
        count = len(self.ids)
        if (
            len(self.image_paths) != count
            or self.table.shape != (count, 5)
            or len(np.unique(self.ids)) != count
            or self.input_image_side < 1
        ):
            raise ValueError("Invalid or duplicate manifest rows")
        if self.image_indices is not None:
            self.image_indices = np.asarray(self.image_indices, dtype=np.int64)
            if self.image_indices.shape != (count,) or (self.image_indices < 0).any():
                raise ValueError("Manifest image indices are not aligned")
        if self.z is not None:
            self.z = np.asarray(self.z, dtype=np.float64)
            if self.z.shape != (count,):
                raise ValueError("Manifest redshifts are not aligned")

    def __len__(self) -> int:
        return len(self.ids)


def read_catalog_last_wins(path: Path) -> dict[int, tuple[float, np.ndarray]]:
    rows: dict[int, tuple[float, np.ndarray]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            if len(fields) < 12:
                raise ValueError(f"Malformed catalogue row in {path}")
            object_id = int(fields[0])
            z = float(fields[6])
            features = np.asarray([float(value) for value in fields[7:12]], dtype=np.float64)
            rows[object_id] = (z, features)
    return rows


def happy_manifest(root: Path, split: str) -> Manifest:
    if split not in ("A", "B", "C", "D"):
        raise ValueError("Happy split must be A/B/C/D")
    catalogue = read_catalog_last_wins(root / f"happy_{split}")
    ids: list[int] = []
    paths: list[str] = []
    table: list[np.ndarray] = []
    redshifts: list[float] = []
    for image_path in sorted((root / f"{split}_imgs").glob("*.npz")):
        try:
            object_id = int(image_path.stem)
        except ValueError:
            continue
        row = catalogue.get(object_id)
        if row is None:
            continue
        z, features = row
        if not np.isfinite(z) or z < 0:
            continue
        ids.append(object_id)
        paths.append(str(image_path))
        table.append(features)
        redshifts.append(z)
    if not ids:
        raise ValueError(f"No labelled Happy images found for {split}")
    return Manifest(
        split=split,
        ids=np.asarray(ids, dtype=np.int64),
        image_paths=paths,
        table=np.stack(table),
        z=np.asarray(redshifts, dtype=np.float64),
        input_image_side=64,
    )


def _manifest_rows(raw: Any, path: Path) -> tuple[dict[str, list[dict[str, Any]]], int | None]:
    if isinstance(raw, dict) and isinstance(raw.get("splits"), dict):
        side = raw.get("input_image_side")
        return raw["splits"], int(side) if side is not None else None
    if isinstance(raw, list):
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in raw:
            grouped.setdefault(str(row["split"]), []).append(row)
        return grouped, None
    raise ValueError(f"Manifest {path} requires top-level splits or a row list")


def read_processed_manifest(path: Path, split: str) -> Manifest:
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        grouped, declared_side = _manifest_rows(raw, path)
    elif suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        grouped, declared_side = _manifest_rows(rows, path)
    elif suffix == ".csv":
        frame = pd.read_csv(path)
        grouped, declared_side = _manifest_rows(frame.to_dict("records"), path)
    elif suffix == ".parquet":
        frame = pd.read_parquet(path)
        grouped, declared_side = _manifest_rows(frame.to_dict("records"), path)
    else:
        raise ValueError("Processed manifest must be JSON, JSONL, CSV or Parquet")
    if split not in grouped:
        raise KeyError(f"Split {split} is absent from {path}")
    latest: dict[int, dict[str, Any]] = {}
    for row in grouped[split]:
        latest[int(row["object_id"])] = row
    ids: list[int] = []
    paths: list[str] = []
    features: list[Any] = []
    redshifts: list[float] = []
    input_sides: list[int] = []
    image_indices: list[int | None] = []
    for object_id, row in latest.items():
        image_path = Path(row.get("image_path", row.get("path", "")))
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        if "features" in row:
            values = list(row["features"])
        else:
            values = [row[name] for name in FEATURE_NAMES]
        z = row.get("z_spec", row.get("z"))
        if z is None or not np.isfinite(float(z)) or float(z) < 0 or len(values) != 5:
            continue
        ids.append(object_id)
        paths.append(str(image_path.resolve()))
        features.append(values)
        redshifts.append(float(z))
        input_sides.append(int(row.get("input_image_side", declared_side or 0)))
        image_index = row.get("array_index", row.get("image_index"))
        image_indices.append(None if image_index is None else int(image_index))
    if not ids:
        raise ValueError(f"No labelled processed rows found for {split}")
    side = declared_side or max(input_sides)
    if side < 1 or any(value not in (0, side) for value in input_sides):
        raise ValueError("Processed rows require one consistent input_image_side")
    has_indices = [index is not None for index in image_indices]
    if any(has_indices) and not all(has_indices):
        raise ValueError("Shared-array manifests require an index on every row")
    indices = np.asarray(image_indices, dtype=np.int64) if all(has_indices) else None
    return Manifest(
        split,
        np.asarray(ids),
        paths,
        np.asarray(features),
        np.asarray(redshifts),
        side,
        indices,
    )


def split_train_valid(
    manifest: Manifest, seed: int = 200, train_fraction: float = 0.85
) -> tuple[Manifest, Manifest]:
    if manifest.split != "A" or manifest.z is None or not 0 < train_fraction < 1:
        raise ValueError("Only labelled A supports the fixed train/validation split")
    train_rows, valid_rows = train_test_split(
        np.arange(len(manifest.ids)), train_size=train_fraction, random_state=seed
    )

    def subset(name: str, rows: np.ndarray) -> Manifest:
        return Manifest(
            name,
            manifest.ids[rows],
            [manifest.image_paths[int(index)] for index in rows],
            manifest.table[rows],
            manifest.z[rows] if manifest.z is not None else None,
            manifest.input_image_side,
            manifest.image_indices[rows] if manifest.image_indices is not None else None,
        )

    return subset("A_train", train_rows), subset("A_valid", valid_rows)


class TableTransform:
    def __init__(self, median: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> None:
        self.median = np.asarray(median, dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        if self.median.shape != self.mean.shape or self.mean.shape != self.scale.shape:
            raise ValueError("Table transform arrays must agree")
        if not all(np.isfinite(value).all() for value in (self.median, self.mean, self.scale)):
            raise ValueError("Table transform must be finite")
        if (self.scale <= 0).any():
            raise ValueError("Table scales must be positive")

    @classmethod
    def fit(cls, table: np.ndarray) -> TableTransform:
        values = np.asarray(table, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 5 or not len(values):
            raise ValueError("TableTransform.fit requires nonempty Bx5 training values")
        observed = np.isfinite(values)
        median = np.zeros(5, dtype=np.float64)
        for column in range(5):
            if observed[:, column].any():
                median[column] = np.median(values[observed[:, column], column])
        imputed = np.where(observed, values, median[None, :])
        mean = imputed.mean(axis=0)
        scale = imputed.std(axis=0)
        scale = np.where(scale > 1e-8, scale, 1.0)
        return cls(median, mean, scale)

    def transform(self, table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = np.asarray(table, dtype=np.float64)
        observed = np.isfinite(values)
        imputed = np.where(observed, values, self.median[None, :])
        scaled = (imputed - self.mean[None, :]) / self.scale[None, :]
        return scaled.astype(np.float32), observed

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "median": self.median.tolist(),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TableTransform:
        return cls(np.asarray(raw["median"]), np.asarray(raw["mean"]), np.asarray(raw["scale"]))


@dataclass
class Preprocessing:
    image_mean: np.ndarray
    image_scale: np.ndarray
    table: TableTransform
    input_image_side: int
    model_image_side: int
    image_samples: int
    image_sample_seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_mean": self.image_mean.tolist(),
            "image_scale": self.image_scale.tolist(),
            "table": self.table.to_dict(),
            "input_image_side": self.input_image_side,
            "model_image_side": self.model_image_side,
            "image_samples": self.image_samples,
            "image_sample_seed": self.image_sample_seed,
            "fit_scope": "A_train_only",
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Preprocessing:
        return cls(
            np.asarray(raw["image_mean"], dtype=np.float32),
            np.asarray(raw["image_scale"], dtype=np.float32),
            TableTransform.from_dict(raw["table"]),
            int(raw["input_image_side"]),
            int(raw["model_image_side"]),
            int(raw["image_samples"]),
            int(raw["image_sample_seed"]),
        )


def _read_image(path: str, model_image_side: int, array_index: int | None = None) -> np.ndarray:
    if Path(path).suffix.lower() == ".npy":
        if array_index is None:
            raise ValueError(f"Shared NPY image {path} requires an array_index")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim != 4 or not 0 <= array_index < len(array):
            raise ValueError(f"Invalid shared NPY image reference: {path}[{array_index}]")
        image = np.asarray(array[array_index], dtype=np.float32)
    else:
        with np.load(path, allow_pickle=False) as archive:
            image = np.asarray(archive["image"], dtype=np.float32)
    if image.ndim != 3:
        raise ValueError(f"Image {path} is not three-dimensional")
    if image.shape[0] == 6 and image.shape[-1] != 6:
        pass
    elif image.shape[-1] == 6:
        image = image.transpose(2, 0, 1)
    else:
        raise ValueError(f"Image {path} does not have six channels")
    height, width = image.shape[-2:]
    if height != width or height < model_image_side:
        raise ValueError(f"Image {path} is smaller than the model crop")
    start = (height - model_image_side) // 2
    return np.ascontiguousarray(
        image[:, start : start + model_image_side, start : start + model_image_side]
    )


def _image_statistics(
    images: np.ndarray, samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray, int]:
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(images), size=min(samples, len(images)), replace=False)
    count = np.zeros(6, dtype=np.int64)
    total = np.zeros(6, dtype=np.float64)
    squared = np.zeros(6, dtype=np.float64)
    for index in selected:
        image = images[int(index)]
        for channel in range(6):
            values = image[channel]
            finite = np.isfinite(values)
            observed = values[finite].astype(np.float64)
            count[channel] += len(observed)
            total[channel] += observed.sum()
            squared[channel] += np.square(observed).sum()
    if (count == 0).any():
        raise ValueError("Every image channel needs a finite training observation")
    mean = total / count
    variance = np.maximum(squared / count - np.square(mean), 0.0)
    scale = np.sqrt(variance)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return mean.astype(np.float32), scale.astype(np.float32), len(selected)


class Cohort:
    def __init__(
        self,
        manifest: Manifest,
        model_image_side: int,
        transform: Preprocessing | None = None,
        labelled: bool = True,
        max_rows: int | None = None,
        sample_seed: int = 200,
        image_samples: int = 2000,
        image_sample_seed: int = 42,
        require_both: bool = False,
    ) -> None:
        if labelled and manifest.z is None:
            raise ValueError("Labelled cohort requires redshifts")
        if max_rows is not None and max_rows < 1:
            raise ValueError("Cohort row limit must be positive")
        rows = np.arange(len(manifest.ids))
        if require_both:
            rows = rows[np.isfinite(manifest.table[rows]).any(axis=1)]
        if max_rows is not None and len(rows) > max_rows:
            rng = np.random.default_rng(sample_seed)
            rows = np.sort(rng.choice(rows, size=max_rows, replace=False))
        self.split = manifest.split
        self.ids = manifest.ids[rows].copy()
        self.image_paths = [manifest.image_paths[int(index)] for index in rows]
        self.image_indices = (
            manifest.image_indices[rows].copy() if manifest.image_indices is not None else None
        )
        raw_table = manifest.table[rows].copy()
        self.z = manifest.z[rows].copy() if labelled and manifest.z is not None else None
        raw_images = np.stack(
            [
                _read_image(
                    self.image_paths[index],
                    model_image_side,
                    None if self.image_indices is None else int(self.image_indices[index]),
                )
                for index in range(len(rows))
            ]
        )
        image_available = np.isfinite(raw_images).reshape(len(rows), -1).any(axis=1)
        if transform is None:
            table_transform = TableTransform.fit(raw_table)
            mean, scale, actual_samples = _image_statistics(
                raw_images, image_samples, image_sample_seed
            )
            transform = Preprocessing(
                mean,
                scale,
                table_transform,
                manifest.input_image_side,
                model_image_side,
                actual_samples,
                image_sample_seed,
            )
        elif transform.input_image_side != manifest.input_image_side:
            raise ValueError("Frozen preprocessing input crop does not match manifest")
        self.transform = transform
        self.images = (
            (raw_images - transform.image_mean[None, :, None, None])
            / transform.image_scale[None, :, None, None]
        ).astype(np.float32)
        self.table_values, self.table_mask = transform.table.transform(raw_table)
        self.image_available = image_available
        self.table_available = np.asarray(self.table_mask.any(axis=1), dtype=bool)
        keep = np.ones(len(rows), dtype=bool)
        if require_both:
            keep = self.image_available & self.table_available
        if not keep.all():
            self.ids = self.ids[keep]
            self.image_paths = [
                path for path, value in zip(self.image_paths, keep, strict=True) if value
            ]
            if self.image_indices is not None:
                self.image_indices = self.image_indices[keep]
            self.images = self.images[keep]
            self.table_values = self.table_values[keep]
            self.table_mask = self.table_mask[keep]
            self.image_available = self.image_available[keep]
            self.table_available = self.table_available[keep]
            if self.z is not None:
                self.z = self.z[keep]
        if not len(self.ids):
            raise ValueError("Cohort is empty after availability filtering")
        self.labelled = labelled
        self.require_both = require_both
        self.duplicate_rows_removed = 0

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def ids_sha256(self) -> str:
        return ids_digest(self.ids)

    def batch(self, rows: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
        indices = np.asarray(rows, dtype=np.int64)
        return {
            "image": torch.as_tensor(self.images[indices], device=device),
            "table_values": torch.as_tensor(self.table_values[indices], device=device),
            "table_mask": torch.as_tensor(self.table_mask[indices], device=device),
            "image_available": torch.as_tensor(self.image_available[indices], device=device),
            "table_available": torch.as_tensor(self.table_available[indices], device=device),
            "object_id": torch.as_tensor(self.ids[indices], device=device),
        }

    def close(self) -> None:
        self.images = np.empty((0,), dtype=np.float32)
