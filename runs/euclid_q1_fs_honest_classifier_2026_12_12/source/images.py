from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


def transform_image(
    flux: np.ndarray,
    rms: np.ndarray,
    valid: np.ndarray,
    normalizer: dict[str, Any],
) -> np.ndarray:
    flux = np.asarray(flux)
    rms = np.asarray(rms)
    valid = np.asarray(valid, dtype=bool)
    if flux.shape != rms.shape or flux.shape != valid.shape:
        raise ValueError("image flux, RMS and valid shapes differ")
    if flux.ndim < 3 or flux.shape[-3:] != (4, 64, 64):
        raise ValueError("expected (...,4,64,64) image arrays")
    scale = np.asarray(normalizer["scale_ujy"], dtype=np.float64)
    mean = np.asarray(normalizer["mean"], dtype=np.float64)
    std = np.asarray(normalizer["std"], dtype=np.float64)
    if scale.shape != (4,) or mean.shape != (8,) or std.shape != (8,):
        raise ValueError("invalid image normalizer shapes")
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("image scales must be finite and positive")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("image moments must be finite and positive")
    finite = np.isfinite(flux) & np.isfinite(rms) & (rms > 0)
    if np.any(valid & ~np.isfinite(flux)) or np.any(valid & ~np.isfinite(rms)):
        raise ValueError("nonfinite measurement marked valid")
    if np.any(valid & (rms <= 0)):
        raise ValueError("nonpositive RMS marked valid")
    valid = valid & finite
    flux_clean = np.where(valid, flux, 0.0).astype(np.float64)
    rms_clean = np.where(valid, rms, 0.0).astype(np.float64)
    scale = scale.reshape((4, 1, 1))
    base = np.concatenate(
        (np.arcsinh(flux_clean / scale), np.log1p(rms_clean / scale)), axis=-3
    )
    mean = mean.reshape((8, 1, 1))
    std = std.reshape((8, 1, 1))
    normalized = (base - mean) / std
    mask = np.concatenate((valid, valid), axis=-3)
    normalized = np.where(mask, normalized, 0.0)
    result = np.concatenate((normalized, valid.astype(np.float64)), axis=-3).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite normalized image")
    return result


class StrongImageStore:
    def __init__(self, index_path: str | Path, normalizer: dict[str, Any]) -> None:
        self.index_path = Path(index_path)
        self.root = self.index_path.parent.parent
        self.normalizer = normalizer
        table = pq.read_table(
            self.index_path,
            columns=["object_id", "available", "chunk_path", "row_index"],
        ).to_pandas()
        if table.object_id.duplicated().any():
            raise ValueError("duplicate strong-image index object_id")
        self.table = table.set_index("object_id")
        if not self.table.index.is_unique:
            raise ValueError("strong-image index is not unique")

    def batch(self, object_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(object_ids, dtype=np.int64)
        if ids.ndim != 1 or not len(ids):
            raise ValueError("nonempty one-dimensional object IDs required")
        try:
            selected = self.table.loc[ids]
        except KeyError as error:
            raise KeyError("object IDs outside strong-image index") from error
        if not selected.available.to_numpy(bool).all():
            raise KeyError("requested strong image is unavailable")
        groups: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for destination, row in enumerate(selected.itertuples()):
            groups[str(row.chunk_path)].append((destination, int(row.row_index)))
        output = np.empty((len(ids), 12, 64, 64), dtype=np.float32)
        for chunk_path, destinations in groups.items():
            rows = np.array([row for _, row in destinations], dtype=np.int64)
            with np.load(self.root / chunk_path, allow_pickle=False) as chunk:
                if not np.array_equal(chunk["object_id"][rows], ids[[d for d, _ in destinations]]):
                    raise ValueError("strong-image chunk object_id mismatch")
                if not chunk["available"][rows].all():
                    raise ValueError("strong-image chunk availability mismatch")
                images = transform_image(
                    chunk["image_flux_uJy"][rows],
                    chunk["image_rms_uJy"][rows],
                    chunk["image_valid"][rows],
                    self.normalizer,
                )
            output[[destination for destination, _ in destinations]] = images
        return output
