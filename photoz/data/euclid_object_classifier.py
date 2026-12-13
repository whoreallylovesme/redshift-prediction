from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FeatureBundle:
    object_id: NDArray[np.int64]
    pixel84: NDArray[np.float32]
    pfinal514: NDArray[np.float32]


def _align(
    object_ids: NDArray[np.int64], source_ids: NDArray[np.int64], values: NDArray[np.float32]
) -> NDArray[np.float32]:
    if len(np.unique(object_ids)) != len(object_ids):
        raise ValueError("Duplicate requested object_id")
    if len(np.unique(source_ids)) != len(source_ids):
        raise ValueError("Duplicate source object_id")
    lookup = {int(value): index for index, value in enumerate(source_ids)}
    try:
        rows = np.array([lookup[int(value)] for value in object_ids], dtype=np.int64)
    except KeyError as error:
        raise KeyError("Feature coverage failure") from error
    return np.asarray(values[rows], dtype=np.float32)


def read_feature_bundle(
    path: Path, object_ids: NDArray[np.int64] | None = None
) -> FeatureBundle:
    with np.load(path, allow_pickle=False) as saved:
        if not {"object_id", "pixel84", "pfinal514"}.issubset(saved.files):
            raise ValueError("Feature bundle requires object_id, pixel84 and pfinal514")
        source_ids = saved["object_id"].astype(np.int64)
        pixel = saved["pixel84"].astype(np.float32)
        pfinal = saved["pfinal514"].astype(np.float32)
    if object_ids is None:
        object_ids = source_ids
    object_ids = np.asarray(object_ids, dtype=np.int64)
    pixel = _align(object_ids, source_ids, pixel)
    pfinal = _align(object_ids, source_ids, pfinal)
    if pixel.shape != (len(object_ids), 84) or pfinal.shape != (len(object_ids), 514):
        raise ValueError("Feature bundle shape mismatch")
    if np.isinf(pixel).any() or not np.isfinite(pfinal).all():
        raise ValueError("Invalid feature values")
    return FeatureBundle(object_id=object_ids, pixel84=pixel, pfinal514=pfinal)
