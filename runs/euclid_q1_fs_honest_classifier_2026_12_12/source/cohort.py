from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

ROLES = ("train", "validation", "calibration", "test")


def _xyz(frame: pd.DataFrame) -> np.ndarray:
    ra = np.deg2rad(pd.to_numeric(frame.ra_deg, errors="raise").to_numpy(float))
    dec = np.deg2rad(pd.to_numeric(frame.dec_deg, errors="raise").to_numpy(float))
    if not np.isfinite(ra).all() or not np.isfinite(dec).all():
        raise ValueError("finite coordinates required")
    return np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )


def _close_pairs(frame: pd.DataFrame, guard_arcsec: float) -> np.ndarray:
    if not 0 < guard_arcsec <= 180 * 3600:
        raise ValueError("invalid spatial guard")
    chord = 2.0 * np.sin(np.deg2rad(guard_arcsec / 3600.0) / 2.0)
    return cKDTree(_xyz(frame)).query_pairs(chord, output_type="ndarray")


def deduplicate_sources(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "object_id",
        "field",
        "tile",
        "source",
        "source_id",
        "target",
        "separation_arcsec",
        "ra_deg",
        "dec_deg",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing cohort columns: {sorted(missing)}")
    result = frame.copy()
    if result.object_id.duplicated().any():
        raise ValueError("duplicate object_id")
    if not result.field.isin(["F", "S"]).all():
        raise ValueError("cohort must contain only F/S rows")
    if not result.target.isin([0, 1, 2]).all():
        raise ValueError("invalid class target")
    source = result.source.astype("string").fillna("").str.strip()
    source_id = result.source_id.astype("string").fillna("").str.strip()
    identified = source.ne("") & source_id.ne("")
    result["_dedup_key"] = "__object__" + result.object_id.astype(str)
    result.loc[identified, "_dedup_key"] = (
        "__source__" + source[identified] + "\x1f" + source_id[identified]
    )
    conflicts = result.groupby("_dedup_key", sort=False).target.nunique()
    if conflicts.gt(1).any():
        raise ValueError("conflicting classes within source identity")
    result["_separation"] = pd.to_numeric(result.separation_arcsec, errors="coerce").fillna(
        np.inf
    )
    result = result.sort_values(
        ["_dedup_key", "_separation", "object_id"], kind="mergesort"
    )
    result = result.drop_duplicates("_dedup_key", keep="first")
    return result.sort_values("object_id").drop(columns=["_dedup_key", "_separation"]).reset_index(
        drop=True
    )


def spatial_components(frame: pd.DataFrame, guard_arcsec: float = 10.0) -> np.ndarray:
    if frame.object_id.duplicated().any() or not len(frame):
        raise ValueError("spatial components require nonempty unique object IDs")
    parent = np.arange(len(frame), dtype=np.int64)

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[max(first_root, second_root)] = min(first_root, second_root)

    owners: dict[tuple[str, int], int] = {}
    for index, row in enumerate(frame.itertuples()):
        key = (str(row.field), int(row.tile))
        if key in owners:
            union(index, owners[key])
        else:
            owners[key] = index
    for first, second in _close_pairs(frame, guard_arcsec):
        union(int(first), int(second))
    roots = np.array([find(index) for index in range(len(frame))])
    return np.unique(roots, return_inverse=True)[1].astype(np.int64)


def split_roles(
    frame: pd.DataFrame,
    components: np.ndarray,
    *,
    seed: int = 20261212,
    min_qso: int = 100,
) -> dict[str, pd.DataFrame]:
    if len(components) != len(frame) or not len(frame):
        raise ValueError("one component per object required")
    work = frame.copy().reset_index(drop=True)
    work["component"] = np.asarray(components, dtype=np.int64)
    strata = work.field.astype(str) + ":" + work.target.astype(str)
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    folds = list(splitter.split(np.zeros(len(work)), strata, groups=work.component))
    indices = {
        "test": folds[0][1],
        "calibration": folds[1][1],
        "validation": folds[2][1],
        "train": np.concatenate([folds[index][1] for index in (3, 4, 5, 6)]),
    }
    roles = {}
    for role in ROLES:
        selected = work.iloc[indices[role]].copy().sort_values("object_id").reset_index(drop=True)
        selected["role"] = role
        if set(selected.target) != {0, 1, 2}:
            raise ValueError(f"{role} does not contain all three classes")
        if selected.target.eq(2).sum() < min_qso:
            raise ValueError(f"insufficient QSO/AGN coverage in {role}")
        for field in ("F", "S"):
            if set(selected.loc[selected.field == field, "target"]) != {0, 1, 2}:
                raise ValueError(f"{role} lacks a class in field {field}")
        roles[role] = selected
    for first in ROLES:
        for second in ROLES:
            if first >= second:
                continue
            left = roles[first]
            right = roles[second]
            if set(left.object_id) & set(right.object_id):
                raise ValueError("object overlap between roles")
            left_owners = set(zip(left.field, left.tile, strict=True))
            right_owners = set(zip(right.field, right.tile, strict=True))
            if left_owners & right_owners:
                raise ValueError("owner overlap between roles")
            if set(left.component) & set(right.component):
                raise ValueError("component overlap between roles")
    assigned = pd.concat(roles.values(), ignore_index=True).sort_values("object_id")
    expected = spatial_components(assigned)
    role_by_expected_component: dict[int, set[str]] = {}
    for component, role in zip(expected, assigned.role, strict=True):
        role_by_expected_component.setdefault(int(component), set()).add(str(role))
    if any(len(values) != 1 for values in role_by_expected_component.values()):
        raise ValueError("10 arcsec guard violation between roles")
    return roles
