import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

IMAGE_SHAPE = (12, 64, 64)

type Array = npt.NDArray[Any]


class EuclidQ1Dataset:
    def __init__(
        self,
        root: Path,
        split: str = "train",
        *,
        images: bool = True,
        columns: tuple[str, ...] | None = None,
    ) -> None:
        self.root = Path(root)
        self.manifest: dict[str, Any] = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        self.split = split
        splits: dict[str, Any] = self.manifest["splits"]
        if split not in splits:
            raise ValueError(f"Unknown split {split!r}. Available: {', '.join(splits)}")
        self.info: dict[str, Any] = splits[split]
        self.path = self.root / "splits" / split
        self.images = images
        self.shards: list[dict[str, Any]] = json.loads(
            (self.root / self.info["shards"]).read_text(encoding="utf-8")
        )
        self.columns = tuple(self.info["default_columns"] if columns is None else columns)
        unknown = set(self.columns) - self.info["arrays"].keys()
        if unknown:
            raise ValueError(f"Unknown array columns {sorted(unknown)} in {split}")
        self._arrays: dict[str, Array] = {}
        self._maps: dict[int, Array] = {}
        self._id_index: Array | None = None

    def __len__(self) -> int:
        return int(self.info["rows"])

    def array(self, column: str) -> Array:
        if column not in self.info["arrays"]:
            raise ValueError(f"Unknown array column {column!r} in {self.split}")
        if column not in self._arrays:
            name = self.info["arrays"][column]
            self._arrays[column] = np.load(
                self.root / name,
                mmap_mode="r",
                allow_pickle=False,
            )
        return self._arrays[column]

    def _rows(self, values: npt.ArrayLike) -> npt.NDArray[np.int64]:
        rows = np.asarray(values)
        if rows.ndim != 1 or (rows.size and rows.dtype.kind not in "iu"):
            raise TypeError("Expected a one-dimensional sequence of integer row numbers")
        if rows.size and (np.any(rows >= len(self)) or np.any(rows < -len(self))):
            raise IndexError("Row outside the split")
        normalized = rows.astype(np.int64, copy=False)
        return np.where(normalized < 0, normalized + len(self), normalized)

    def rows_for_ids(self, object_ids: npt.ArrayLike) -> npt.NDArray[np.int64]:
        ids = np.asarray(object_ids)
        if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
            raise TypeError("Expected a one-dimensional sequence of integer object IDs")
        if self._id_index is None:
            self._id_index = np.load(
                self.path / "id_index.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
        sorted_ids = self._id_index["object_id"]
        pos = np.searchsorted(sorted_ids, ids)
        found = pos < len(sorted_ids)
        found[found] &= sorted_ids[pos[found]] == ids[found]
        if not found.all():
            raise KeyError(f"IDs outside {self.split}: {ids[~found][:8].tolist()}")
        return np.asarray(self._id_index["row"][pos], dtype=np.int64)

    def _image_map(self, shard: int) -> Array:
        if shard not in self._maps:
            info = self.shards[shard]
            self._maps[shard] = np.memmap(
                self.root / info["path"],
                dtype=info["dtype"],
                offset=info["offset"],
                shape=tuple(info["shape"]),
                mode="r",
            )
        return self._maps[shard]

    def batch(self, indices: npt.ArrayLike) -> dict[str, Array]:
        rows = self._rows(indices)
        data = {column: self.array(column)[rows] for column in self.columns}
        if self.images:
            shard_ids = self.array("shard")[rows]
            inner = self.array("row_in_shard")[rows]
            out = np.empty((len(rows), *IMAGE_SHAPE), dtype=self.info["image_dtype"])
            for shard in np.unique(shard_ids):
                select = np.flatnonzero(shard_ids == shard)
                out[select] = self._image_map(int(shard))[inner[select]]
            data["image"] = out
        return data

    def close(self) -> None:
        self._maps.clear()
        self._arrays.clear()
        self._id_index = None
