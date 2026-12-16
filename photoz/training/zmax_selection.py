from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import h5py
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lib.utils.artifacts import sha256_file
from lib.utils.utils import load_yaml_as
from photoz.data.star_selection import SELECTION_SETS, load_star_selection

EXTRA_SET_NAMES = frozenset({"d2", "d3", "d4", "d5"})


class LabelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    labels: Path
    column: str = Field(min_length=1)


class ZmaxSelectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["euclid_zmax_selection"]
    base_selection: Path
    expected_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    zmax: float = Field(default=1.5, allow_inf_nan=False)
    out_dir: Path
    packet: Path
    cdfs_labels: Path
    ho_reference: Path
    north_labels: Path
    extra_sets: dict[str, LabelSpec]
    h6_labels: Path

    @model_validator(mode="after")
    def validate_extra_sets(self) -> ZmaxSelectionConfig:
        if set(self.extra_sets) != EXTRA_SET_NAMES:
            raise ValueError(f"extra_sets must contain exactly {sorted(EXTRA_SET_NAMES)}")
        return self


def _resolve_config(config_path: Path) -> ZmaxSelectionConfig:
    config_path = config_path.resolve()
    cfg = load_yaml_as(config_path, ZmaxSelectionConfig)
    root = Path.cwd()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    return cfg.model_copy(
        update={
            "base_selection": resolve(cfg.base_selection),
            "out_dir": resolve(cfg.out_dir),
            "packet": resolve(cfg.packet),
            "cdfs_labels": resolve(cfg.cdfs_labels),
            "ho_reference": resolve(cfg.ho_reference),
            "north_labels": resolve(cfg.north_labels),
            "extra_sets": {
                name: spec.model_copy(update={"labels": resolve(spec.labels)})
                for name, spec in cfg.extra_sets.items()
            },
            "h6_labels": resolve(cfg.h6_labels),
        }
    )


def _same_z(left: float, right: float) -> bool:
    return bool(left == right or (np.isnan(left) and np.isnan(right)))


def _insert_labels(
    target: dict[int, float],
    ids: NDArray[np.int64],
    z: NDArray[np.float64],
    context: str,
) -> None:
    if ids.ndim != 1 or z.ndim != 1 or len(ids) != len(z):
        raise ValueError(f"{context} object_id and z must be equal-length vectors")
    for raw_id, raw_z in zip(ids, z, strict=True):
        object_id = int(raw_id)
        value = float(raw_z)
        if object_id in target and not _same_z(target[object_id], value):
            raise ValueError(f"{context} label conflict for object_id {object_id}")
        target[object_id] = value


def _array_label_map(
    ids: NDArray[Any], z: NDArray[Any], context: str
) -> dict[int, float]:
    result: dict[int, float] = {}
    _insert_labels(
        result,
        np.asarray(ids, dtype=np.int64),
        np.asarray(z, dtype=np.float64),
        context,
    )
    return result


def _read_label_map(path: Path, column: str, context: str) -> dict[int, float]:
    frame = pd.read_parquet(path, columns=["object_id", column])
    return _array_label_map(
        frame["object_id"].to_numpy(), frame[column].to_numpy(), context
    )


def _load_label_maps(cfg: ZmaxSelectionConfig) -> dict[str, dict[int, float]]:
    with h5py.File(cfg.packet, "r") as handle:
        object_id = handle["object_id"][:]
        train_rows = handle["train_indices"][:]
        valid_rows = handle["valid_indices"][:]
        f_train = _array_label_map(
            object_id[train_rows], handle["train_z"][:], "f_train"
        )
        valid = _array_label_map(
            object_id[valid_rows], handle["valid_z"][:], "valid"
        )
    cdfs = _read_label_map(cfg.cdfs_labels, "z", "cdfs")
    ho = _read_label_map(cfg.ho_reference, "z_reference", "ho")
    north = _read_label_map(cfg.north_labels, "z_strong", "north")
    maps = {
        "f_train": f_train,
        "valid": valid,
        "cdfs": cdfs,
        "muse": ho,
        "hos": ho,
        "ho": ho,
        "north": north,
        "nb": north,
        "h6": _read_label_map(cfg.h6_labels, "z", "h6"),
    }
    for name, spec in cfg.extra_sets.items():
        maps[name] = _read_label_map(spec.labels, spec.column, name)
    return maps


def _zval_label_map(maps: Mapping[str, dict[int, float]]) -> dict[int, float]:
    result: dict[int, float] = {}
    for name in ("f_train", "valid", "cdfs", "ho"):
        source = maps[name]
        ids = np.asarray(list(source), dtype=np.int64)
        z = np.asarray([source[object_id] for object_id in ids], dtype=np.float64)
        _insert_labels(result, ids, z, "zval")
    return result


def _panel_z(ids: NDArray[np.int64], labels: Mapping[int, float]) -> NDArray[np.float64]:
    return np.asarray([labels.get(int(object_id), np.nan) for object_id in ids], dtype=np.float64)


def _filter_panels(
    cfg: ZmaxSelectionConfig,
    panels: Mapping[str, NDArray[np.int64]],
) -> tuple[dict[str, NDArray[np.int64]], dict[str, dict[str, Any]]]:
    maps = _load_label_maps(cfg)
    maps["zval"] = _zval_label_map(maps)
    zval_ids = panels["zval"]
    missing = [int(object_id) for object_id in zval_ids if int(object_id) not in maps["zval"]]
    if missing:
        raise ValueError(f"zval label coverage failure for IDs: {missing[:20]}")
    zval_z = _panel_z(zval_ids, maps["zval"])
    if not np.isfinite(zval_z).all():
        bad = zval_ids[~np.isfinite(zval_z)]
        raise ValueError(f"zval requires finite labels; invalid IDs: {bad[:20].tolist()}")

    selection: dict[str, NDArray[np.int64]] = {}
    counts: dict[str, dict[str, Any]] = {}
    for name in SELECTION_SETS:
        ids = panels[name]
        z = zval_z if name == "zval" else _panel_z(ids, maps[name])
        remove = np.isfinite(z) & (z > cfg.zmax)
        keep = ~remove
        kept_z = z[keep]
        finite_kept_z = kept_z[np.isfinite(kept_z)]
        selection[name] = ids[keep].astype(np.int64, copy=False)
        counts[name] = {
            "input": len(ids),
            "removed": int(remove.sum()),
            "kept": int(keep.sum()),
            "nan_kept": int(np.isnan(kept_z).sum()),
            "max_kept_z": float(finite_kept_z.max()) if len(finite_kept_z) else None,
        }
    return selection, counts


def _fingerprint(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256_file(path)}


def _audit_inputs(config_path: Path, cfg: ZmaxSelectionConfig) -> dict[str, Any]:
    return {
        "config": _fingerprint(config_path.resolve()),
        "base_selection": _fingerprint(cfg.base_selection),
        "packet": _fingerprint(cfg.packet),
        "cdfs_labels": _fingerprint(cfg.cdfs_labels),
        "ho_reference": _fingerprint(cfg.ho_reference),
        "north_labels": _fingerprint(cfg.north_labels),
        "extra_sets": {
            name: {**_fingerprint(spec.labels), "column": spec.column}
            for name, spec in cfg.extra_sets.items()
        },
        "h6_labels": _fingerprint(cfg.h6_labels),
    }


def run_build(config_path: Path) -> None:
    config_path = Path(config_path)
    cfg = _resolve_config(config_path)
    selection_path = cfg.out_dir / "selection.npz"
    audit_path = cfg.out_dir / "audit.json"
    if cfg.out_dir.is_dir() and selection_path.is_file() and audit_path.is_file():
        raise FileExistsError(f"complete output already exists: {cfg.out_dir}")

    frozen = load_star_selection(cfg.base_selection)
    if frozen is None:
        raise AssertionError("base_selection is required")
    if frozen.sha256 != cfg.expected_sha256:
        raise ValueError(
            "base selection SHA-256 mismatch: "
            f"expected {cfg.expected_sha256}, got {frozen.sha256}"
        )
    selection, counts = _filter_panels(cfg, frozen.ids)

    cfg.out_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{cfg.out_dir.name}.tmp-", dir=cfg.out_dir.parent))
    work_selection = work / "selection.npz"
    np.savez(work_selection, allow_pickle=False, **selection)
    audit = {
        "model": cfg.model,
        "zmax": cfg.zmax,
        "nan_policy": "keep",
        "removal_policy": "isfinite(z) and z > zmax",
        "zval_policy": "full coverage and finite z from F train, F valid, CDFS and HO only",
        "inputs": _audit_inputs(config_path, cfg),
        "outputs": {
            "selection": {**_fingerprint(work_selection), "path": str(selection_path)}
        },
        "counts": {"sets": counts},
    }
    (work / "audit.json").write_text(
        json.dumps(audit, indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )
    if cfg.out_dir.exists() or cfg.out_dir.is_symlink():
        backup = cfg.out_dir.with_name(f"{cfg.out_dir.name}.incomplete-{uuid4().hex}")
        cfg.out_dir.rename(backup)
    work.rename(cfg.out_dir)
