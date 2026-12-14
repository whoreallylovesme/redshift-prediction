from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import h5py
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lib.utils.artifacts import sha256_file
from lib.utils.torch_utils import configure_torch
from lib.utils.utils import load_yaml_as, pick_device
from photoz.data.star_selection import SELECTION_SETS, _selection_ids
from photoz.training.star_features import (
    ExistingFeatures,
    H5FeatureComputer,
    PacketSource,
    load_existing_bundles,
    max_abs_difference,
    nan_mask_differences,
)

EVAL_NAMES = ("nb", "d2", "d3", "d4", "d5", "h6")
CLASSIFIER_ID = "euclid_q1/fs_honest_classifier"
CLASSIFIER_RELEASE = "v1"


class StarSelectionEvalSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    packet: Path


class StarSelectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["euclid_star_selection"]
    packet: Path
    cdfs_packet: Path
    ho_packet: Path
    eval_sets: list[StarSelectionEvalSet]
    baseline_meta: Path
    normalizers: Path
    pfinal_state: Path
    table_descriptor: Path
    feature_bundles: list[Path]
    out_dir: Path
    device: str = "auto"
    num_threads: int = Field(default=2, gt=0)
    memory_fraction: float = Field(default=0.1, gt=0, le=1)
    batch_size: int = Field(default=128, gt=0)
    parity_samples: int = Field(default=64, ge=0)
    parity_seed: int = 20261214
    parity_feature_tolerance: float | None = Field(default=0.02, gt=0)

    @model_validator(mode="after")
    def validate_eval_sets(self) -> StarSelectionConfig:
        names = [item.name for item in self.eval_sets]
        if len(set(names)) != len(names):
            raise ValueError("eval_sets names must be unique")
        allowed = set(EVAL_NAMES) | {"ho"}
        if set(names) != allowed:
            raise ValueError(f"eval_sets must contain exactly {sorted(allowed)}")
        return self


def _resolve_config(config_path: Path) -> StarSelectionConfig:
    config_path = config_path.resolve()
    cfg = load_yaml_as(str(config_path), StarSelectionConfig)
    root = Path.cwd()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    return cfg.model_copy(
        update={
            "packet": resolve(cfg.packet),
            "cdfs_packet": resolve(cfg.cdfs_packet),
            "ho_packet": resolve(cfg.ho_packet),
            "eval_sets": [
                item.model_copy(update={"packet": resolve(item.packet)})
                for item in cfg.eval_sets
            ],
            "baseline_meta": resolve(cfg.baseline_meta),
            "normalizers": resolve(cfg.normalizers),
            "pfinal_state": resolve(cfg.pfinal_state),
            "table_descriptor": resolve(cfg.table_descriptor),
            "feature_bundles": [resolve(path) for path in cfg.feature_bundles],
            "out_dir": resolve(cfg.out_dir),
        }
    )


def _load_classifier() -> Any:
    from photoz.models.euclid_object_classifier import EuclidObjectClassifier

    return EuclidObjectClassifier.load_frozen(
        model_id=CLASSIFIER_ID, release=CLASSIFIER_RELEASE
    )


def _load_pfinal_model(path: Path, device: Any) -> Any:
    from photoz.training.star_features import _load_pfinal_model as load

    return load(path, device)


def _union_ids(panels: Mapping[str, NDArray[np.int64]]) -> NDArray[np.int64]:
    nonempty = [panels[name] for name in SELECTION_SETS if len(panels[name])]
    if not nonempty:
        raise ValueError("At least one panel ID is required")
    combined = np.concatenate(nonempty)
    unique, first = np.unique(combined, return_index=True)
    result: NDArray[np.int64] = unique[np.argsort(first, kind="stable")].astype(np.int64)
    return result


def _load_sources_and_panels(
    cfg: StarSelectionConfig,
) -> tuple[list[PacketSource], dict[str, NDArray[np.int64]]]:
    sources: list[PacketSource] = []
    by_path: dict[Path, PacketSource] = {}

    def source(name: str, path: Path) -> PacketSource:
        key = path.resolve()
        if key not in by_path:
            by_path[key] = PacketSource.load(name, path)
            sources.append(by_path[key])
        return by_path[key]

    packet = source("packet", cfg.packet)
    cdfs = source("cdfs_packet", cfg.cdfs_packet)
    ho = source("ho_packet", cfg.ho_packet)
    eval_sources = {
        item.name: source(f"eval:{item.name}", item.packet) for item in cfg.eval_sets
    }
    if not np.array_equal(eval_sources["ho"].object_id, ho.object_id):
        raise ValueError("eval ho packet must have the same ordered IDs as ho_packet")
    with h5py.File(cfg.packet, "r") as handle:
        f_train = packet.take(handle["train_indices"][:])
        valid = packet.take(handle["valid_indices"][:])
        north = packet.take(handle["test_indices"][:])
    baseline = json.loads(cfg.baseline_meta.read_text())
    zval = _selection_ids(np.asarray(baseline["zval"]["ids"], dtype=np.int64), "zval")
    panels = {
        "f_train": f_train,
        "valid": valid,
        "cdfs": cdfs.object_id.copy(),
        "muse": ho.object_id.copy(),
        "hos": ho.object_id.copy(),
        "zval": zval,
        "north": north,
        "ho": ho.object_id.copy(),
        **{name: eval_sources[name].object_id.copy() for name in EVAL_NAMES},
    }
    for name, values in panels.items():
        _selection_ids(values, name)
    return sources, panels


def _predict_all(
    classifier: Any,
    pixel84: NDArray[np.float32],
    pfinal514: NDArray[np.float32],
    batch_size: int,
) -> NDArray[np.int64]:
    predictions = []
    for begin in range(0, len(pixel84), batch_size):
        end = begin + batch_size
        result = classifier.predict(pixel84[begin:end], pfinal514[begin:end])
        predictions.append(np.asarray(result.prediction, dtype=np.int64))
    if not predictions:
        return np.empty(0, dtype=np.int64)
    prediction = np.concatenate(predictions)
    if prediction.shape != (len(pixel84),) or not np.isin(prediction, [0, 1, 2]).all():
        raise ValueError("Classifier returned invalid predictions")
    return prediction


def _compute_missing(
    *,
    sources: list[PacketSource],
    missing: NDArray[np.int64],
    union_lookup: Mapping[int, int],
    existing: ExistingFeatures,
    computer: H5FeatureComputer,
) -> None:
    remaining = np.ones(len(missing), dtype=np.bool_)
    missing_lookup = {int(value): index for index, value in enumerate(missing)}
    for source in sources:
        requested = missing[remaining]
        if not len(requested):
            break
        ids, rows = source.locate(requested)
        if not len(ids):
            continue
        pixel, pfinal = computer.compute(source, rows)
        for index, value in enumerate(ids):
            union_row = union_lookup[int(value)]
            existing.pixel84[union_row] = pixel[index]
            existing.pfinal514[union_row] = pfinal[index]
            remaining[missing_lookup[int(value)]] = False
    if remaining.any():
        absent = missing[remaining]
        raise KeyError(f"H5 feature coverage failure for IDs: {absent[:20].tolist()}")


def _parity(
    *,
    cfg: StarSelectionConfig,
    sources: list[PacketSource],
    union: NDArray[np.int64],
    existing: ExistingFeatures,
    prediction: NDArray[np.int64],
    computer: H5FeatureComputer | None,
    classifier: Any,
) -> dict[str, Any]:
    rng = np.random.default_rng(cfg.parity_seed)
    union_lookup = {int(value): index for index, value in enumerate(union)}
    existing_ids = union[existing.mask]
    packets: dict[str, Any] = {}
    for source in sources:
        candidates = np.flatnonzero(np.isin(source.object_id, existing_ids))
        count = min(cfg.parity_samples, len(candidates))
        rows = (
            np.sort(rng.choice(candidates, size=count, replace=False)).astype(np.int64)
            if count
            else np.empty(0, dtype=np.int64)
        )
        entry: dict[str, Any] = {
            "path": str(source.path),
            "samples": count,
            "object_id": source.object_id[rows].tolist(),
            "pixel84_max_abs_difference": None,
            "pfinal514_max_abs_difference": None,
            "pixel84_nan_mask_differences": 0,
            "pfinal514_nan_mask_differences": 0,
            "prediction_disagreements": 0,
        }
        if count:
            if computer is None:
                raise AssertionError("parity requires an H5 feature computer")
            pixel, pfinal = computer.compute(source, rows)
            positions = np.asarray(
                [union_lookup[int(value)] for value in source.object_id[rows]],
                dtype=np.int64,
            )
            recomputed = _predict_all(classifier, pixel, pfinal, cfg.batch_size)
            entry["pixel84_max_abs_difference"] = max_abs_difference(
                existing.pixel84[positions], pixel
            )
            entry["pfinal514_max_abs_difference"] = max_abs_difference(
                existing.pfinal514[positions], pfinal
            )
            entry["pixel84_nan_mask_differences"] = nan_mask_differences(
                existing.pixel84[positions], pixel
            )
            entry["pfinal514_nan_mask_differences"] = nan_mask_differences(
                existing.pfinal514[positions], pfinal
            )
            entry["prediction_disagreements"] = int(
                np.count_nonzero(recomputed != prediction[positions])
            )
        packets[source.name] = entry
    return {
        "seed": cfg.parity_seed,
        "samples_per_packet": cfg.parity_samples,
        "feature_tolerance": cfg.parity_feature_tolerance,
        "packets": packets,
    }


def _validate_parity(parity: Mapping[str, Any]) -> None:
    failures = []
    raw_tolerance = parity["feature_tolerance"]
    tolerance = None if raw_tolerance is None else float(raw_tolerance)
    for name, entry in parity["packets"].items():
        if entry["prediction_disagreements"]:
            failures.append(f"{name}: {entry['prediction_disagreements']} class disagreements")
        for key in ("pixel84_max_abs_difference", "pfinal514_max_abs_difference"):
            value = entry[key]
            if (
                tolerance is not None
                and value is not None
                and (not np.isfinite(value) or value > tolerance)
            ):
                failures.append(f"{name}: {key}={value} exceeds {tolerance}")
    if failures:
        raise RuntimeError("feature parity failed: " + "; ".join(failures))


def _fingerprint(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": sha256_file(path)}


def _audit_inputs(config_path: Path, cfg: StarSelectionConfig) -> dict[str, Any]:
    inputs = {
        "config": _fingerprint(config_path.resolve()),
        "packet": _fingerprint(cfg.packet),
        "cdfs_packet": _fingerprint(cfg.cdfs_packet),
        "ho_packet": _fingerprint(cfg.ho_packet),
        "baseline_meta": _fingerprint(cfg.baseline_meta),
        "normalizers": _fingerprint(cfg.normalizers),
        "pfinal_state": _fingerprint(cfg.pfinal_state),
        "table_descriptor": _fingerprint(cfg.table_descriptor),
        "feature_bundles": [_fingerprint(path) for path in cfg.feature_bundles],
        "eval_sets": [
            {"name": item.name, **_fingerprint(item.packet)} for item in cfg.eval_sets
        ],
    }
    return inputs


def run_build(config_path: Path) -> None:
    config_path = Path(config_path)
    cfg = _resolve_config(config_path)
    sources, panels = _load_sources_and_panels(cfg)
    union = _union_ids(panels)
    union_lookup = {int(value): index for index, value in enumerate(union)}
    existing = load_existing_bundles(cfg.feature_bundles, union)
    device = pick_device(cfg.device)
    configure_torch(cfg.num_threads, cfg.memory_fraction, device)
    classifier = _load_classifier()
    missing = union[~existing.mask]
    computer: H5FeatureComputer | None = None
    if len(missing) or cfg.parity_samples:
        model = _load_pfinal_model(cfg.pfinal_state, device)
        normalizers = json.loads(cfg.normalizers.read_text())
        descriptor = np.load(cfg.table_descriptor, allow_pickle=False)
        computer = H5FeatureComputer(
            model=model,
            normalizer=normalizers["image"],
            descriptor=descriptor,
            device=device,
            batch_size=cfg.batch_size,
        )
    if len(missing):
        if computer is None:
            raise AssertionError("missing features require an H5 feature computer")
        _compute_missing(
            sources=sources,
            missing=missing,
            union_lookup=union_lookup,
            existing=existing,
            computer=computer,
        )
    prediction = _predict_all(
        classifier, existing.pixel84, existing.pfinal514, cfg.batch_size
    )
    selection: dict[str, NDArray[np.int64]] = {}
    set_counts: dict[str, dict[str, int]] = {}
    for name in SELECTION_SETS:
        ids = panels[name]
        positions = np.asarray([union_lookup[int(value)] for value in ids], dtype=np.int64)
        keep = prediction[positions] != 0
        selection[name] = ids[keep].astype(np.int64)
        set_counts[name] = {
            "input": len(ids),
            "kept": int(keep.sum()),
            "removed": int((~keep).sum()),
            "existing": int(existing.mask[positions].sum()),
            "computed": int((~existing.mask[positions]).sum()),
        }
    parity = _parity(
        cfg=cfg,
        sources=sources,
        union=union,
        existing=existing,
        prediction=prediction,
        computer=computer,
        classifier=classifier,
    )
    _validate_parity(parity)
    cfg.out_dir.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{cfg.out_dir.name}.tmp-", dir=cfg.out_dir.parent))
    work_selection = work / "selection.npz"
    work_features = work / "features.npz"
    np.savez(work_selection, allow_pickle=False, **selection)
    np.savez(
        work_features,
        object_id=union,
        pixel84=existing.pixel84.astype(np.float32),
        pfinal514=existing.pfinal514.astype(np.float32),
        prediction=prediction.astype(np.int64),
    )
    selection_path = cfg.out_dir / "selection.npz"
    features_path = cfg.out_dir / "features.npz"
    audit = {
        "policy": {
            "model_id": CLASSIFIER_ID,
            "release": CLASSIFIER_RELEASE,
            "prediction": "calibrated_argmax",
            "class_names": ["STAR", "GALAXY", "QSO"],
            "removed_class": 0,
            "kept_classes": [1, 2],
            "spectroscopy_overrides_predictions": False,
            "feature_source": "existing bundles first, otherwise native H5",
            "pfinal514_order": [
                "encoded.image.features",
                "encoded.table.features",
                "encoded.image.available",
                "encoded.table.available",
            ],
        },
        "inputs": _audit_inputs(config_path, cfg),
        "outputs": {
            "selection": {**_fingerprint(work_selection), "path": str(selection_path)},
            "features": {**_fingerprint(work_features), "path": str(features_path)},
        },
        "counts": {
            "union": len(union),
            "existing": int(existing.mask.sum()),
            "computed": len(missing),
            "removed": sum(counts["removed"] for counts in set_counts.values()),
            "sets": set_counts,
        },
        "parity": parity,
    }
    (work / "audit.json").write_text(json.dumps(audit, indent=1) + "\n")
    if cfg.out_dir.exists() or cfg.out_dir.is_symlink():
        backup = cfg.out_dir.with_name(f"{cfg.out_dir.name}.incomplete-{uuid4().hex}")
        cfg.out_dir.rename(backup)
    work.rename(cfg.out_dir)
