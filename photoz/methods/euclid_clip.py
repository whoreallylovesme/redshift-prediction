from __future__ import annotations

from collections.abc import Sequence
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lib.models.artifact_registry import model_file, read_release_manifest
from lib.utils.log import log_event
from lib.utils.torch_utils import configure_torch
from lib.utils.utils import check, pick_device
from photoz.data.euclid_packet import Packet
from photoz.data.euclid_report import load_predictions
from photoz.models.nn.euclid_clip import BinNet
from photoz.training.euclid_clip_finetune import (
    InferenceConfig,
    load_config,
    load_finetuned,
    photoz_metrics,
    pool_arrays,
    predict_sets,
    prepare_split,
    save_predictions,
)


def load_inference_model(
    section: InferenceConfig,
    tag: str,
    seed: int,
    state_dir: Path,
    device: torch.device,
    *,
    root: Path | Traversable | None = None,
) -> BinNet:
    if (section.model_id is None) != (section.release is None):
        raise ValueError("Registry inference requires both model_id and release")
    if section.model_id is not None and section.release is not None:
        manifest = read_release_manifest(section.model_id, section.release, root=root)
        with model_file(section.model_id, section.release, f"weights_{seed}", root=root) as path:
            return load_finetuned(
                path,
                device,
                architecture=section.architecture,
                environment=manifest.environment,
            )
    return load_finetuned(
        state_dir / f"{tag}_{seed}_state.pt", device, architecture=section.architecture
    )


def save_ensemble_predictions(
    pred_dir: Path, tag: str, seeds: Sequence[int]
) -> Path:
    predictions = load_predictions(pred_dir, tag, seeds)
    output: dict[str, Any] = {}
    for name, stack in predictions.items():
        output[f"{name}_object_id"] = stack.ids
        output[f"{name}_z"] = stack.mean
    path = pred_dir / f"{tag}_ensemble_pred.npz"
    np.savez(path, **output)
    return path


def run_inference(config_path: Path) -> None:
    cfg = load_config(config_path)
    if cfg.inference is None:
        raise ValueError("config needs an inference section")
    section = cfg.inference
    if (section.model_id is None) != (section.release is None):
        raise ValueError("Registry inference requires both model_id and release")
    seeds = section.seeds or [cfg.seed]
    state_dir = section.state_dir or cfg.out_dir
    names = [f"{cfg.tag}_{seed}" for seed in seeds]
    registry = section.model_id is not None
    for name in names:
        if not registry:
            check((state_dir / f"{name}_state.pt").exists(), f"missing state for {name}")
        out = section.out_dir / f"{name}_pred.npz"
        check(not out.exists(), f"exclusive output: {out}")
    ensemble_path = section.out_dir / f"{cfg.tag}_ensemble_pred.npz"
    check(not ensemble_path.exists(), f"exclusive output: {ensemble_path}")
    section.out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(cfg.device)
    configure_torch(cfg.num_threads, cfg.memory_fraction, device)
    packet = Packet(cfg.packet)
    split = prepare_split(cfg, packet)
    zval = pool_arrays(split.pool, np.flatnonzero(split.mask), split.overrides)
    for seed, name in zip(seeds, names, strict=True):
        model = load_inference_model(section, cfg.tag, seed, state_dir, device)
        preds = predict_sets(model, cfg, packet, split, zval, device)
        save_predictions(section.out_dir / f"{name}_pred.npz", preds)
        log_event(
            phase="inference",
            run=name,
            sets={k: int(len(p.object_id)) for k, p in preds.items()},
            zval=photoz_metrics(split.z, preds["zval"].z),
        )
    packet.close()
    ensemble_path = save_ensemble_predictions(section.out_dir, cfg.tag, seeds)
    log_event(phase="ensemble", path=str(ensemble_path))
