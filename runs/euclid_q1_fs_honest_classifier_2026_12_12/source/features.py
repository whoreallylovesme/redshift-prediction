from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROLES = ("train", "validation", "calibration", "test")


def load_cohort_identifiers(cohort_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    ids = []
    roles = []
    for role in ROLES:
        table = pq.read_table(cohort_dir / f"{role}.parquet", columns=["object_id", "role"])
        frame = table.to_pandas()
        if len(frame) != 1 and not frame.role.eq(role).all():
            raise ValueError(f"invalid role in {role}.parquet")
        if len(frame) == 1 and frame.role.iloc[0] != role:
            raise ValueError(f"invalid role in {role}.parquet")
        ids.append(frame.object_id.to_numpy(np.int64))
        roles.append(frame.role.to_numpy(str))
    result_ids = np.concatenate(ids)
    result_roles = np.concatenate(roles)
    if len(np.unique(result_ids)) != len(result_ids):
        raise ValueError("duplicate cohort object_id")
    return result_ids, result_roles


def align_feature_rows(
    object_ids: np.ndarray,
    source_ids: np.ndarray,
    values: np.ndarray,
    *,
    source_rows: np.ndarray | None = None,
    name: str = "features",
) -> np.ndarray:
    object_ids = np.asarray(object_ids, dtype=np.int64)
    source_ids = np.asarray(source_ids, dtype=np.int64)
    values = np.asarray(values)
    if object_ids.ndim != 1 or source_ids.ndim != 1 or values.ndim != 2:
        raise ValueError(f"{name} requires one-dimensional IDs and a feature matrix")
    if len(np.unique(object_ids)) != len(object_ids):
        raise ValueError(f"duplicate requested {name} object_id")
    if len(np.unique(source_ids)) != len(source_ids):
        raise ValueError(f"duplicate source {name} object_id")
    if source_rows is None:
        source_rows = np.arange(len(source_ids), dtype=np.int64)
    source_rows = np.asarray(source_rows, dtype=np.int64)
    if (
        len(source_ids) != len(values)
        or len(source_rows) != len(source_ids)
        or len(np.unique(source_rows)) != len(source_rows)
        or (source_rows < 0).any()
        or (source_rows >= len(values)).any()
    ):
        raise ValueError(f"invalid {name} source rows")
    lookup = {int(value): int(row) for value, row in zip(source_ids, source_rows, strict=True)}
    try:
        selected = np.array([lookup[int(value)] for value in object_ids], dtype=np.int64)
    except KeyError as error:
        raise KeyError(f"{name} coverage failure") from error
    result = np.asarray(values[selected])
    if len(result) != len(object_ids) or np.isinf(result).any():
        raise ValueError(f"invalid shape or infinite values in {name}")
    return result
