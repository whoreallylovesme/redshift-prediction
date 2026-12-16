from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lib.utils.artifacts import sha256_file

SELECTION_SETS = (
    "f_train",
    "valid",
    "cdfs",
    "muse",
    "hos",
    "zval",
    "north",
    "nb",
    "ho",
    "d2",
    "d3",
    "d4",
    "d5",
    "h6",
)


@dataclass(frozen=True)
class StarSelection:
    path: Path
    sha256: str
    ids: Mapping[str, NDArray[np.int64]]

    def mask(self, name: str, object_ids: np.ndarray) -> np.ndarray:
        if name not in self.ids:
            raise KeyError(f"unknown selection set: {name}")
        object_ids = np.asarray(object_ids)
        if object_ids.ndim != 1:
            raise ValueError("object_ids must be one-dimensional")
        kept = self.ids[name]
        if not np.isin(kept, object_ids).all():
            raise ValueError(f"selection {name} must be a subset of object_ids")
        result: NDArray[np.bool_] = np.isin(object_ids, kept)
        return result


def _selection_ids(values: NDArray[Any], name: str) -> NDArray[np.int64]:
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype != np.int64:
        raise ValueError(f"{name} IDs must be one-dimensional int64 arrays")
    if len(np.unique(values)) != len(values):
        raise ValueError(f"{name} IDs must be unique")
    return values


def load_star_selection(path: Path | None) -> StarSelection | None:
    if path is None:
        return None
    path = Path(path)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(SELECTION_SETS):
            raise ValueError(f"selection.npz requires exactly {SELECTION_SETS}")
        ids = {name: _selection_ids(saved[name], name).copy() for name in SELECTION_SETS}
    return StarSelection(path=path, sha256=sha256_file(path), ids=ids)
