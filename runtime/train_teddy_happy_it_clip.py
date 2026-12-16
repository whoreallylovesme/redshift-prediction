from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import hashlib
import inspect
import json
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from lib.dataloaders import teddy_happy_it_clip as data_module
from lib.dataloaders.teddy_happy_it_clip import Cohort, Manifest, Preprocessing
from lib.models import capsnet_dey_capacity, capsnet_dey_latent, capsnet_dey_variants
from lib.models import teddy_happy_it_clip as model_module
from lib.models.nn import capsnet
from lib.models.teddy_happy_it_clip import ARMS, ITCLIP, build_matched_arm, state_digest

N_BINS = 200
Z_MAX = 6.0
EDGES = np.linspace(0.0, float(np.log1p(Z_MAX)), N_BINS + 1)
CENTRES = 0.5 * (EDGES[1:] + EDGES[:-1])


@dataclass(frozen=True)
class Recipe:
    seed: int = 200
    ssl_epochs: int = 12
    ft_epochs: int = 40
    ssl_batch: int = 256
    ft_batch: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-4
    temperature: float = 0.1
    warmup_epochs: int = 5
    gradient_clip: float = 5.0
    z_reweight: float = 0.5
    device: str = "cuda"

    def validate(self) -> None:
        if (
            self.seed < 1
            or self.ssl_epochs <= self.warmup_epochs
            or self.ft_epochs <= self.warmup_epochs
        ):
            raise ValueError("Seed and post-warmup epoch budgets must be positive")
        if self.ssl_batch < 2 or self.ft_batch < 1 or self.warmup_epochs != 5:
            raise ValueError("Invalid batch size or fixed warmup")
        if self.lr <= 0 or self.weight_decay < 0 or self.gradient_clip <= 0:
            raise ValueError("Invalid AdamW or gradient clipping settings")
        if self.temperature != 0.1 or self.z_reweight != 0.5:
            raise ValueError("Temperature and density weighting are fixed")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(pending, path)


def state_copy(model: nn.Module) -> dict[str, Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def schedule_lr(epoch: int, epochs: int, recipe: Recipe) -> float:
    if not 1 <= epoch <= epochs or epochs <= recipe.warmup_epochs:
        raise ValueError("Epoch is outside the fixed warmup/cosine schedule")
    if epoch <= recipe.warmup_epochs:
        return recipe.lr * epoch / recipe.warmup_epochs
    fraction = (epoch - recipe.warmup_epochs) / (epochs - recipe.warmup_epochs)
    return float(recipe.lr * 0.5 * (1 + np.cos(np.pi * fraction)))


def d4(image: Tensor, codes: Tensor) -> Tensor:
    if image.ndim != 4 or image.shape[-1] != image.shape[-2] or codes.shape != (len(image),):
        raise ValueError("D4 requires square images and one code per object")
    if torch.any((codes < 0) | (codes > 7)):
        raise ValueError("D4 code outside 0..7")
    transformed = torch.empty_like(image)
    for code in range(8):
        selected = codes == code
        if not selected.any():
            continue
        value = torch.rot90(image[selected], code % 4, dims=(-2, -1))
        transformed[selected] = value.flip(-1) if code >= 4 else value
    return transformed


def soft_target(log_z: np.ndarray, edges: np.ndarray = EDGES) -> np.ndarray:
    values = np.asarray(log_z, dtype=np.float64)
    boundaries = np.asarray(edges, dtype=np.float64)
    if values.ndim != 1 or len(boundaries) != N_BINS + 1 or not np.isfinite(values).all():
        raise ValueError("Soft targets require finite log1p(z) and 200-bin edges")
    centres = 0.5 * (boundaries[1:] + boundaries[:-1])
    x = np.clip((values - centres[0]) / (centres[1] - centres[0]), 0, N_BINS - 1 - 1e-6)
    low = np.floor(x).astype(int)
    fraction = x - low
    target = np.zeros((len(values), N_BINS), dtype=np.float32)
    target[np.arange(len(values)), low] = 1 - fraction
    target[np.arange(len(values)), low + 1] = fraction
    return target


def density_weights(z: np.ndarray, power: float = 0.5) -> tuple[np.ndarray, dict[str, Any]]:
    redshift = np.asarray(z, dtype=np.float64)
    if (
        redshift.ndim != 1
        or not len(redshift)
        or not np.isfinite(redshift).all()
        or (redshift < 0).any()
    ):
        raise ValueError("Density weights require finite nonnegative training redshifts")
    log_z = np.log1p(redshift)
    edges = np.linspace(0, log_z.max() + 1e-9, 31)
    counts = np.histogram(log_z, edges)[0].astype(float)
    bins = np.clip(np.digitize(log_z, edges) - 1, 0, 29)
    raw = np.maximum(counts[bins], 1.0) ** (-power)
    first = float(raw.mean())
    clipped = np.minimum(raw / first, 10.0)
    second = float(clipped.mean())
    weights = (clipped / second).astype(np.float32)
    return weights, {
        "power": power,
        "histogram_edges_log1pz": edges.tolist(),
        "histogram_counts": counts.astype(int).tolist(),
        "first_normalizer": first,
        "post_clip_normalizer": second,
        "pre_second_normalization_cap": 10.0,
        "fit_scope": "A_train_labels_only",
    }


def point_metrics(z_spec: np.ndarray, z_pred: np.ndarray) -> dict[str, float | int]:
    truth = np.asarray(z_spec, dtype=np.float64)
    prediction = np.asarray(z_pred, dtype=np.float64)
    if (
        truth.ndim != 1
        or prediction.shape != truth.shape
        or not len(truth)
        or not np.isfinite(truth).all()
        or not np.isfinite(prediction).all()
        or (truth <= -1).any()
    ):
        raise ValueError("Aligned finite z_spec/z_pred arrays required")
    delta = (prediction - truth) / (1 + truth)
    bias = float(np.median(delta))
    outlier_n = int(np.count_nonzero(np.abs(delta) >= 0.15))
    return {
        "n": len(truth),
        "bias": bias,
        "nmad": float(1.4826 * np.median(np.abs(delta - bias))),
        "outlier_n": outlier_n,
        "outlier_fraction": outlier_n / len(truth),
        "outlier_percent": 100 * outlier_n / len(truth),
    }


def _quantiles(pdf: np.ndarray, edges: np.ndarray, levels: list[float]) -> np.ndarray:
    cdf = np.cumsum(pdf, axis=1)
    rows = np.arange(len(pdf))
    output = []
    for level in levels:
        index = (cdf >= level).argmax(axis=1)
        previous = np.where(index > 0, cdf[rows, np.maximum(index - 1, 0)], 0.0)
        fraction = (level - previous) / np.maximum(pdf[rows, index], 1e-12)
        output.append(edges[index] + fraction * np.diff(edges)[index])
    return np.stack(output, axis=1)


def prediction_metrics(
    z_spec: np.ndarray, pdf: np.ndarray, edges: np.ndarray = EDGES
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    truth = np.asarray(z_spec, dtype=np.float64)
    probability = np.asarray(pdf, dtype=np.float64)
    boundaries = np.asarray(edges, dtype=np.float64)
    if (
        probability.shape != (len(truth), N_BINS)
        or boundaries.shape != (N_BINS + 1,)
        or not np.isfinite(probability).all()
        or (probability < 0).any()
        or not np.allclose(probability.sum(axis=1), 1, atol=1e-6)
        or not np.all(np.diff(boundaries) > 0)
    ):
        raise ValueError("Finite normalized PDF200 and increasing edges required")
    quantiles = _quantiles(probability, boundaries, [0.16, 0.5, 0.84])
    z_pred = np.expm1(quantiles[:, 1])
    delta = (z_pred - truth) / (1 + truth)
    centres = 0.5 * (boundaries[1:] + boundaries[:-1])
    step = centres[None, :] >= np.log1p(truth)[:, None]
    widths = np.diff(boundaries)
    crps = (
        ((np.cumsum(probability, axis=1) - step) ** 2).sum(axis=1) * widths[0]
        if np.allclose(widths, widths[0])
        else (((np.cumsum(probability, axis=1) - step) ** 2) * widths[None, :]).sum(axis=1)
    )
    record: dict[str, Any] = point_metrics(truth, z_pred)
    record.update(
        crps=float(crps.mean()),
        crps_units="log1p(z)",
        coverage68=float(
            np.mean((np.log1p(truth) >= quantiles[:, 0]) & (np.log1p(truth) <= quantiles[:, 2]))
        ),
        point_estimate="median_of_log1pz_pdf",
        delta_definition="(z_pred-z_spec)/(1+z_spec)",
        nmad_definition="1.4826*median(abs(delta-median(delta)))",
        outlier_definition="abs(delta)>=0.15",
    )
    return record, z_pred, delta, crps


def _atomic_savez(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(pending, path)


def save_pdf(
    path: Path, ids: np.ndarray, z_spec: np.ndarray, pdf: np.ndarray, edges: np.ndarray = EDGES
) -> dict[str, Any]:
    stored_pdf = np.asarray(pdf, dtype=np.float32)
    metrics, z_pred, delta, crps = prediction_metrics(z_spec, stored_pdf, edges)
    object_ids = np.asarray(ids, dtype=np.int64)
    if object_ids.shape != np.asarray(z_spec).shape or len(np.unique(object_ids)) != len(
        object_ids
    ):
        raise ValueError("Prediction IDs must be aligned and unique")
    _atomic_savez(
        path,
        object_id=object_ids,
        z_spec=np.asarray(z_spec, dtype=np.float64),
        z_pred=z_pred,
        delta=delta,
        crps_log1pz=crps,
        bin_mass_log1pz=stored_pdf,
        edges_log1pz=np.asarray(edges, dtype=np.float64),
    )
    write_json(path.with_name(path.stem + "_metrics.json"), metrics)
    return metrics


def audit_saved_pdf(
    path: Path, expected_ids: np.ndarray, expected_z: np.ndarray, stored_metrics: dict[str, Any]
) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as saved:
        ids = np.asarray(saved["object_id"], dtype=np.int64)
        truth = np.asarray(saved["z_spec"], dtype=np.float64)
        point = np.asarray(saved["z_pred"], dtype=np.float64)
        delta_saved = np.asarray(saved["delta"], dtype=np.float64)
        crps_saved = np.asarray(saved["crps_log1pz"], dtype=np.float64)
        pdf = np.asarray(saved["bin_mass_log1pz"], dtype=np.float64)
        edges = np.asarray(saved["edges_log1pz"], dtype=np.float64)
    if (
        not np.array_equal(ids, np.asarray(expected_ids, dtype=np.int64))
        or not np.array_equal(truth, np.asarray(expected_z, dtype=np.float64))
        or pdf.shape != (len(ids), 200)
        or edges.shape != (201,)
        or not np.isfinite(pdf).all()
        or (pdf < 0).any()
        or not np.allclose(pdf.sum(axis=1), 1, atol=1e-6)
    ):
        raise ValueError(f"Saved PDF identity or normalization mismatch: {path}")
    cdf = np.cumsum(pdf, axis=1)
    median_log = np.empty(len(ids), dtype=np.float64)
    for row in range(len(ids)):
        index = int(np.flatnonzero(cdf[row] >= 0.5)[0])
        previous = cdf[row, index - 1] if index else 0.0
        fraction = (0.5 - previous) / max(pdf[row, index], 1e-12)
        median_log[row] = edges[index] + fraction * (edges[index + 1] - edges[index])
    recomputed_point = np.expm1(median_log)
    delta = (recomputed_point - truth) / (1 + truth)
    centres = 0.5 * (edges[1:] + edges[:-1])
    step = centres[None, :] >= np.log1p(truth)[:, None]
    crps = (((cdf - step) ** 2) * np.diff(edges)[None, :]).sum(axis=1)
    if (
        not np.allclose(point, recomputed_point, rtol=0, atol=1e-10)
        or not np.allclose(delta_saved, delta, rtol=0, atol=1e-10)
        or not np.allclose(crps_saved, crps, rtol=1e-10, atol=1e-12)
    ):
        raise ValueError(f"Saved point/delta/CRPS mismatch: {path}")
    bias = float(np.median(delta))
    outlier_n = int(np.count_nonzero(np.abs(delta) >= 0.15))
    actual: dict[str, Any] = {
        "n": len(ids),
        "bias": bias,
        "nmad": float(1.4826 * np.median(np.abs(delta - bias))),
        "outlier_n": outlier_n,
        "outlier_fraction": outlier_n / len(ids),
        "outlier_percent": 100 * outlier_n / len(ids),
        "crps": float(crps.mean()),
        "crps_units": "log1p(z)",
        "audit_status": "PASS",
    }
    for key in ("n", "bias", "nmad", "outlier_n", "outlier_fraction", "outlier_percent", "crps"):
        if not np.isclose(actual[key], stored_metrics[key], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Stored metric {key} does not match saved PDF: {path}")
    return actual


def read_config(path: Path) -> tuple[dict[str, Any], Recipe]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema") != "TEDDY_HAPPY_IT_CLIP_MATCHED_V1":
        raise ValueError("Unexpected Teddy/Happy I/T CLIP schema")
    recipe = Recipe(**{key.name: raw[key.name] for key in fields(Recipe) if key.name in raw})
    recipe.validate()
    expected = {
        "seed": 200,
        "ssl_epochs": 12,
        "ft_epochs": 40,
        "ssl_batch": 256,
        "ft_batch": 128,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "temperature": 0.1,
        "warmup_epochs": 5,
        "gradient_clip": 5.0,
        "z_reweight": 0.5,
        "device": "cuda",
    }
    if any(getattr(recipe, key) != value for key, value in expected.items()):
        raise ValueError("The scientific 12SSL/40FT matched recipe cannot be changed")
    if raw.get("arms") != ARMS or raw.get("n_bins") != 200 or raw.get("z_max") != 6.0:
        raise ValueError("Exactly four matched arms and PDF200 log1p(z<=6) are required")
    if raw.get("train_fraction") != 0.85:
        raise ValueError("The historical A split is fixed to 85/15")
    dataset = raw.get("dataset", {})
    raw["output_root"] = str(Path(raw["output_root"]).resolve())
    if "root" in dataset:
        dataset["root"] = str(Path(dataset["root"]).resolve())
    if "manifest_path" in dataset:
        dataset["manifest_path"] = str(Path(dataset["manifest_path"]).resolve())
    if not Path(raw["output_root"]).is_absolute():
        raise ValueError("output_root must be absolute")
    if dataset.get("kind") == "happy_npz":
        if raw.get("expected_a_rows") != 39579 or dataset.get("input_image_side") != 64:
            raise ValueError("Happy scientific cohort or image side mismatch")
        expected_cohorts = {"A_train": 33642, "A_valid": 5937, "B": 39360, "C": 22747, "D": 47499}
        if raw.get("expected_cohorts") != expected_cohorts:
            raise ValueError("Happy frozen cohort sizes do not match the historical release")
    elif dataset.get("kind") == "processed_manifest":
        if (
            dataset.get("input_image_side") != 112
            or not Path(dataset["manifest_path"]).is_absolute()
        ):
            raise ValueError("Teddy requires an absolute crop112 processed manifest")
    else:
        raise ValueError("Dataset kind must be happy_npz or processed_manifest")
    if dataset.get("model_image_side") != 64:
        raise ValueError("The matched six-channel model crop is 64")
    if not isinstance(raw["cpu_threads"], int) or raw["cpu_threads"] < 1:
        raise ValueError("CPU thread limit must be positive")
    if not 0 < raw["gpu_memory_fraction"] <= 0.5:
        raise ValueError("GPU fraction must leave memory for co-located work")
    if raw["smoke_ssl_rows"] < raw["smoke_steps"] * recipe.ssl_batch:
        raise ValueError("SSL smoke needs enough rows for all full batches")
    if raw["smoke_train_rows"] < raw["smoke_steps"] * recipe.ft_batch:
        raise ValueError("FT smoke needs enough rows for all full batches")
    return raw, recipe


def source_receipt(config_path: Path) -> dict[str, Any]:
    modules = (
        data_module,
        model_module,
        capsnet,
        capsnet_dey_capacity,
        capsnet_dey_latent,
        capsnet_dey_variants,
        sys.modules[__name__],
    )
    return {
        "config": {"path": str(config_path), "sha256": sha256_file(config_path)},
        "sources": {
            module.__name__: {
                "path": inspect.getfile(module),
                "sha256": sha256_file(Path(inspect.getfile(module))),
            }
            for module in modules
        },
    }


@torch.no_grad()
def infer_pdf(
    model: nn.Module, cohort: Cohort, device: torch.device, batch_size: int
) -> np.ndarray:
    model.eval()
    masses = np.empty((len(cohort), N_BINS), dtype=np.float32)
    for start in range(0, len(cohort), batch_size):
        rows = np.arange(start, min(start + batch_size, len(cohort)))
        batch = cohort.batch(rows, device)
        if not (batch["image_available"] | batch["table_available"]).all():
            raise ValueError("Cannot predict a wholly missing object")
        logits = model(**{key: value for key, value in batch.items() if key != "object_id"})
        masses[rows] = torch.softmax(logits.float(), dim=1).cpu().numpy()
    if not np.isfinite(masses).all() or not np.allclose(masses.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Inference produced invalid PDF200")
    return masses


def _optimizer_step(
    model: nn.Module,
    clip: ITCLIP,
    optimizer: torch.optim.Optimizer,
    parameters: list[nn.Parameter],
    batch: dict[str, Tensor],
    generator: torch.Generator,
    phase: str,
    recipe: Recipe,
    target: Tensor | None,
    weights: Tensor | None,
) -> tuple[float, dict[str, int]]:
    codes = torch.randint(
        8, (len(batch["image"]),), generator=generator, device=batch["image"].device
    )
    batch["image"] = d4(batch["image"], codes)
    optimizer.zero_grad(set_to_none=True)
    if phase == "ssl":
        loss, counts = clip(batch)
    else:
        if target is None or weights is None:
            raise ValueError("FT needs soft targets and density weights")
        logits = model(**{key: value for key, value in batch.items() if key != "object_id"}).float()
        log_probability = torch.log_softmax(logits, dim=1)
        loss = (weights * -(target * log_probability).sum(dim=1)).sum() / weights.sum()
        counts = {}
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, recipe.gradient_clip)
    if not torch.isfinite(norm):
        raise ValueError("Non-finite gradient norm")
    optimizer.step()
    return float(loss.detach()), counts


def fit_phase(
    clip: ITCLIP,
    cohort: Cohort,
    recipe: Recipe,
    phase: str,
    out: Path,
    *,
    validation: Cohort | None = None,
    initialization: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    step_limit: int | None = None,
) -> dict[str, Any]:
    recipe.validate()
    if phase not in ("ssl", "ft") or (phase == "ssl") != (validation is None):
        raise ValueError("SSL has no labelled validation; FT requires A validation")
    if phase == "ssl" and cohort.z is not None:
        raise ValueError("SSL cohort must not expose z_spec to the trainer")
    if phase == "ft" and (cohort.z is None or validation is None or validation.z is None):
        raise ValueError("FT requires labelled A train and validation")
    if np.intersect1d(cohort.ids, validation.ids).size if validation is not None else False:
        raise ValueError("A train/validation IDs must be disjoint")
    if step_limit is not None and step_limit < 1:
        raise ValueError("Smoke step limit must be positive")
    out.mkdir(parents=True, exist_ok=False)
    initial = initialization or {}
    origin = provenance or {}
    write_json(out / "initialization.json", initial)
    write_json(out / "provenance.json", origin)
    write_json(out / "preprocessing.json", cohort.transform.to_dict())
    _atomic_savez(out / "cohort_ids.npz", object_id=cohort.ids)
    device = torch.device(recipe.device)
    model: nn.Module = clip if phase == "ssl" else clip.downstream
    model.to(device)
    parameters = clip.ssl_parameters() if phase == "ssl" else list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=recipe.lr, weight_decay=recipe.weight_decay)
    epochs = recipe.ssl_epochs if phase == "ssl" else recipe.ft_epochs
    batch_size = recipe.ssl_batch if phase == "ssl" else recipe.ft_batch
    offset = 1000 if phase == "ssl" else 3000
    model_module.reset_rng(recipe.seed + offset)
    generator = torch.Generator(device=device).manual_seed(recipe.seed + offset + 1000)
    rng = np.random.default_rng(recipe.seed + (1000 if phase == "ssl" else 0))
    targets = weights_array = None
    if phase == "ft":
        assert cohort.z is not None
        targets = soft_target(np.log1p(cohort.z))
        weights_array, weight_receipt = density_weights(cohort.z, recipe.z_reweight)
        write_json(out / "row_weights.json", weight_receipt)
    original_head = state_digest(clip.downstream.photoz_head.state_dict())
    history: list[dict[str, Any]] = []
    total_steps = 0
    started = time.monotonic()
    step_times: list[float] = []
    try:
        stop_early = False
        for epoch in range(1, epochs + 1):
            model.train()
            lr = schedule_lr(epoch, epochs, recipe)
            for group in optimizer.param_groups:
                group["lr"] = lr
            order = rng.permutation(len(cohort))
            stop = len(order) - batch_size + 1 if phase == "ssl" else len(order)
            seen = 0
            loss_sum = 0.0
            pair_examples: dict[str, int] = {}
            step_times = []
            for offset_rows in range(0, stop, batch_size):
                rows = order[offset_rows : offset_rows + batch_size]
                batch = cohort.batch(rows, device)
                target = weight = None
                if targets is not None and weights_array is not None:
                    target = torch.as_tensor(targets[rows], device=device)
                    weight = torch.as_tensor(weights_array[rows], device=device)
                step_started = time.monotonic()
                loss, counts = _optimizer_step(
                    model,
                    clip,
                    optimizer,
                    parameters,
                    batch,
                    generator,
                    phase,
                    recipe,
                    target,
                    weight,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_times.append(time.monotonic() - step_started)
                seen += len(rows)
                loss_sum += loss * len(rows)
                for key, count in counts.items():
                    pair_examples[key] = pair_examples.get(key, 0) + count
                total_steps += 1
                if step_limit is not None and total_steps >= step_limit:
                    stop_early = True
                    break
            if not seen:
                raise ValueError("Empty full-batch epoch")
            row: dict[str, Any] = {
                "epoch": epoch,
                "lr": lr,
                "loss": loss_sum / seen,
                "examples": seen,
                "steps": len(step_times),
                "seconds": sum(step_times),
                "pair_examples": pair_examples,
            }
            if phase == "ft" and step_limit is None and (epoch % 5 == 0 or epoch == epochs):
                assert validation is not None and validation.z is not None
                pdf = infer_pdf(model, validation, device, batch_size)
                row["validation"] = prediction_metrics(validation.z, pdf)[0]
            history.append(row)
            print(json.dumps({"phase": phase, **row}, allow_nan=False), flush=True)
            if stop_early:
                break
        if (
            phase == "ssl"
            and state_digest(clip.downstream.photoz_head.state_dict()) != original_head
        ):
            raise ValueError("SSL changed the downstream photo-z head")
        smoke = step_limit is not None
        state_name = ("smoke_" if smoke else "") + (
            "clip_state.pt" if phase == "ssl" else "ft_state.pt"
        )
        torch.save(state_copy(model), out / state_name)
        products = {
            state_name: {
                "sha256": sha256_file(out / state_name),
                "bytes": (out / state_name).stat().st_size,
            }
        }
        scores = None
        if phase == "ft" and not smoke:
            assert validation is not None and validation.z is not None
            pdf = infer_pdf(model, validation, device, batch_size)
            scores = save_pdf(out / "valid_pdf.npz", validation.ids, validation.z, pdf)
            products["valid_pdf.npz"] = {
                "sha256": sha256_file(out / "valid_pdf.npz"),
                "bytes": (out / "valid_pdf.npz").stat().st_size,
            }
        if smoke:
            if total_steps != step_limit:
                raise ValueError("Insufficient full batches for requested smoke")
            result: dict[str, Any] = {
                "status": "ACTUAL_FULL_BATCH_SMOKE_PASS_NOT_SCIENTIFIC_FIT",
                "phase": phase,
                "full_batch": batch_size,
                "full_optimizer_steps": total_steps,
                "rows": len(cohort),
                "median_step_seconds": float(np.median(step_times)),
                "max_step_seconds": max(step_times),
                "scientific_fit_admitted_by_this_probe": False,
            }
        else:
            if len(history) != epochs:
                raise ValueError("Fixed epoch budget did not complete")
            result = {
                "status": "COMPLETE_A_TRAIN_ONLY_SSL" if phase == "ssl" else "COMPLETE_A_ONLY_FT",
                "phase": phase,
                "rows": len(cohort),
                "ids_sha256": cohort.ids_sha256,
                "epochs": epochs,
                "steps": total_steps,
                "selection": f"final_epoch_{epochs}" if phase == "ft" else None,
                "final_validation": scores,
                "products": products,
                "BCD_used": False,
            }
        result.update(
            arm=initial.get("arm"),
            initialization=initial,
            provenance=origin,
            ssl_downstream_head_unchanged=phase == "ssl",
            ssl_z_spec_used=False if phase == "ssl" else None,
            elapsed_seconds=time.monotonic() - started,
            gpu_max_allocated_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else 0,
            gpu_max_reserved_bytes=torch.cuda.max_memory_reserved(device)
            if device.type == "cuda"
            else 0,
            products=products,
        )
        write_json(out / "history.json", history)
        write_json(out / "complete.json", result)
        return result
    finally:
        cohort.close()
        if validation is not None:
            validation.close()


def validate_ft_closure(receipt: dict[str, Any], history: list[dict[str, Any]], arm: str) -> None:
    if (
        receipt.get("status") != "COMPLETE_A_ONLY_FT"
        or receipt.get("phase") != "ft"
        or receipt.get("arm", arm) != arm
        or receipt.get("epochs") != 40
        or receipt.get("selection") != "final_epoch_40"
        or receipt.get("BCD_used") is not False
        or len(history) != 40
        or [row.get("epoch") for row in history] != list(range(1, 41))
        or "ft_state.pt" not in receipt.get("products", {})
    ):
        raise ValueError(f"FT is not a frozen final-epoch-40 closure for {arm}")


def validate_ssl_closure(receipt: dict[str, Any], arm: str) -> None:
    if not ARMS[arm]["ssl"]:
        raise ValueError(f"{arm} has no scientific SSL phase")
    if (
        receipt.get("status") != "COMPLETE_A_TRAIN_ONLY_SSL"
        or receipt.get("phase") != "ssl"
        or receipt.get("arm", arm) != arm
        or receipt.get("epochs") != 12
        or receipt.get("ssl_downstream_head_unchanged") is not True
        or receipt.get("ssl_z_spec_used") is not False
        or receipt.get("BCD_used") is not False
        or "clip_state.pt" not in receipt.get("products", {})
    ):
        raise ValueError(f"SSL is not a complete A-fit-only closure for {arm}")


def assert_initializer_parity(
    receipts: tuple[dict[str, Any], dict[str, Any]], arms: tuple[str, str]
) -> None:
    keys = (
        "initial_downstream_sha256",
        "initial_image_sha256",
        "initial_table_sha256",
        "initial_head_sha256",
    )
    for key in keys:
        if receipts[0].get(key) != receipts[1].get(key):
            raise ValueError(f"Matched initializer mismatch for {arms}: {key}")


def _manifest_for(config: dict[str, Any], split: str) -> Manifest:
    dataset = config["dataset"]
    if dataset["kind"] == "happy_npz":
        manifest = data_module.happy_manifest(Path(dataset["root"]), split)
    else:
        manifest = data_module.read_processed_manifest(Path(dataset["manifest_path"]), split)
    if manifest.input_image_side != dataset["input_image_side"]:
        raise ValueError("Configured input crop does not match the data manifest")
    expected = (config.get("expected_cohorts") or {}).get(split)
    if expected is not None and len(manifest.ids) != expected:
        raise ValueError(f"Unexpected {split} cohort size: {len(manifest.ids)} != {expected}")
    if split == "A" and config.get("expected_a_rows") is not None:
        if len(manifest.ids) != config["expected_a_rows"]:
            raise ValueError("Historical labelled image+spec-z A cohort mismatch")
    return manifest


def _a_manifests(config: dict[str, Any]) -> tuple[Manifest, Manifest]:
    train, valid = data_module.split_train_valid(
        _manifest_for(config, "A"), seed=config["seed"], train_fraction=config["train_fraction"]
    )
    expected = config.get("expected_cohorts") or {}
    for name, manifest in (("A_train", train), ("A_valid", valid)):
        if name in expected and len(manifest.ids) != expected[name]:
            raise ValueError(f"Unexpected {name} split size")
    return train, valid


def _fit_preprocessing(config: dict[str, Any], smoke: bool) -> Preprocessing:
    train, _valid = _a_manifests(config)
    cohort = Cohort(
        train,
        config["dataset"]["model_image_side"],
        labelled=False,
        max_rows=config["smoke_train_rows"] if smoke else None,
        sample_seed=config["seed"],
        image_samples=config["image_samples"],
        image_sample_seed=config["image_sample_seed"],
    )
    transform = cohort.transform
    cohort.close()
    return transform


def _load_preprocessing(path: Path) -> Preprocessing:
    return Preprocessing.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _provenance(
    config_path: Path, arm: str, gpu_uuid: str, config: dict[str, Any]
) -> dict[str, Any]:
    receipt = source_receipt(config_path)
    receipt.update(
        arm=arm,
        gpu_uuid=gpu_uuid,
        torch_version=torch.__version__,
        precision="FP32_TF32",
        gpu_memory_fraction=config["gpu_memory_fraction"],
        ssl_checkpoint=None,
        BCD_used_for_training=False,
    )
    return receipt


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_ssl_for_ft(
    clip: ITCLIP, root: Path, arm: str, initial: dict[str, Any]
) -> tuple[Preprocessing, dict[str, Any]]:
    ssl_dir = root / arm / "ssl"
    complete_path = ssl_dir / "complete.json"
    checkpoint = ssl_dir / "clip_state.pt"
    if not complete_path.is_file() or not checkpoint.is_file():
        raise ValueError("Completed arm-specific SSL is required before FT")
    receipt = _read_json(complete_path)
    validate_ssl_closure(receipt, arm)
    assert_initializer_parity((initial, receipt["initialization"]), (arm, arm))
    if sha256_file(checkpoint) != receipt["products"]["clip_state.pt"]["sha256"]:
        raise ValueError("SSL checkpoint SHA mismatch")
    clip.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return _load_preprocessing(ssl_dir / "preprocessing.json"), {
        "path": str(checkpoint),
        "sha256": sha256_file(checkpoint),
        "completion_sha256": sha256_file(complete_path),
    }


def _evaluate_cohorts(
    clip: ITCLIP,
    config: dict[str, Any],
    recipe: Recipe,
    transform: Preprocessing,
    output: Path,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    products: dict[str, Any] = {}
    for split in ("B", "C", "D"):
        manifest = _manifest_for(config, split)
        cohort = Cohort(
            manifest,
            config["dataset"]["model_image_side"],
            transform=transform,
            labelled=True,
            max_rows=config["smoke_bcd_rows"] if smoke else None,
            sample_seed=config["seed"],
        )
        try:
            pdf = infer_pdf(clip.downstream, cohort, device, recipe.ft_batch)
            path = output / f"{split}_pdf.npz"
            stored = save_pdf(
                path, cohort.ids, cohort.z if cohort.z is not None else np.array([]), pdf
            )
            audited = audit_saved_pdf(
                path, cohort.ids, cohort.z if cohort.z is not None else np.array([]), stored
            )
            results[split] = audited
            products[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        finally:
            cohort.close()
    return {"metrics": results, "products": products}


def run_smoke(
    config_path: Path, config: dict[str, Any], recipe: Recipe, arm: str, gpu_uuid: str
) -> None:
    root = Path(config["output_root"]) / "smoke" / arm
    if root.exists():
        raise ValueError("Smoke output already exists; refusing to overwrite it")
    clip, initial = build_matched_arm(arm, recipe.seed, config["dataset"]["model_image_side"])
    provenance = _provenance(config_path, arm, gpu_uuid, config)
    train_manifest, valid_manifest = _a_manifests(config)
    if ARMS[arm]["ssl"]:
        transform = _fit_preprocessing(config, smoke=True)
        ssl_cohort = Cohort(
            train_manifest,
            config["dataset"]["model_image_side"],
            transform=transform,
            labelled=False,
            max_rows=config["smoke_ssl_rows"],
            sample_seed=config["seed"],
            require_both=True,
        )
        fit_phase(
            clip,
            ssl_cohort,
            recipe,
            "ssl",
            root / "ssl",
            initialization=initial,
            provenance=provenance,
            step_limit=config["smoke_steps"],
        )
    else:
        transform = _fit_preprocessing(config, smoke=True)
    train = Cohort(
        train_manifest,
        config["dataset"]["model_image_side"],
        transform=transform,
        labelled=True,
        max_rows=config["smoke_train_rows"],
        sample_seed=config["seed"],
    )
    valid = Cohort(
        valid_manifest,
        config["dataset"]["model_image_side"],
        transform=transform,
        labelled=True,
        max_rows=config["smoke_valid_rows"],
        sample_seed=config["seed"],
    )
    fit_phase(
        clip,
        train,
        recipe,
        "ft",
        root / "ft",
        validation=valid,
        initialization=initial,
        provenance=provenance,
        step_limit=config["smoke_steps"],
    )
    evaluated = _evaluate_cohorts(
        clip, config, recipe, transform, root / "bcd", torch.device(recipe.device), smoke=True
    )
    result = {
        "status": "ACTUAL_2_STEP_FULL_BATCH_SMOKE_PASS_NOT_SCIENTIFIC",
        "arm": arm,
        "ssl_steps": config["smoke_steps"] if ARMS[arm]["ssl"] else 0,
        "ft_steps": config["smoke_steps"],
        "full_ssl_batch": recipe.ssl_batch if ARMS[arm]["ssl"] else None,
        "full_ft_batch": recipe.ft_batch,
        "cohorts": {
            "ssl": config["smoke_ssl_rows"] if ARMS[arm]["ssl"] else 0,
            "train": len(train.ids),
            "valid": len(valid.ids),
        },
        "initialization": initial,
        "provenance": provenance,
        "bcd_smoke": evaluated,
        "BCD_used_for_training_or_selection": False,
        "scientific_result": False,
    }
    write_json(root / "complete.json", result)
    print(json.dumps({"status": result["status"], "out": str(root)}), flush=True)


def run_ssl(
    config_path: Path, config: dict[str, Any], recipe: Recipe, arm: str, gpu_uuid: str
) -> None:
    if not ARMS[arm]["ssl"]:
        raise ValueError(f"{arm} is a random-initialized arm without SSL")
    root = Path(config["output_root"])
    clip, initial = build_matched_arm(arm, recipe.seed, config["dataset"]["model_image_side"])
    transform = _fit_preprocessing(config, smoke=False)
    train, _valid = _a_manifests(config)
    cohort = Cohort(
        train,
        config["dataset"]["model_image_side"],
        transform=transform,
        labelled=False,
        require_both=True,
    )
    provenance = _provenance(config_path, arm, gpu_uuid, config)
    provenance["ssl_cohort"] = {
        "split": "A_train",
        "rows": len(cohort),
        "ids_sha256": cohort.ids_sha256,
        "paired_I_T_only": True,
        "z_spec_available_to_ssl_cohort": cohort.z is not None,
        "A_validation_BCD_rows": 0,
    }
    result = fit_phase(
        clip,
        cohort,
        recipe,
        "ssl",
        root / arm / "ssl",
        initialization=initial,
        provenance=provenance,
    )
    print(json.dumps({"status": result["status"], "out": str(root / arm / "ssl")}), flush=True)


def run_ft(
    config_path: Path, config: dict[str, Any], recipe: Recipe, arm: str, gpu_uuid: str
) -> None:
    root = Path(config["output_root"])
    clip, initial = build_matched_arm(arm, recipe.seed, config["dataset"]["model_image_side"])
    provenance = _provenance(config_path, arm, gpu_uuid, config)
    transform = None
    if ARMS[arm]["ssl"]:
        transform, ssl_receipt = _load_ssl_for_ft(clip, root, arm, initial)
        provenance["ssl_checkpoint"] = ssl_receipt
    train_manifest, valid_manifest = _a_manifests(config)
    train = Cohort(
        train_manifest,
        config["dataset"]["model_image_side"],
        transform=transform,
        labelled=True,
        image_samples=config["image_samples"],
        image_sample_seed=config["image_sample_seed"],
    )
    valid = Cohort(
        valid_manifest,
        config["dataset"]["model_image_side"],
        transform=train.transform,
        labelled=True,
    )
    provenance["cohorts"] = {
        "train": {"split": "A_train", "rows": len(train), "ids_sha256": train.ids_sha256},
        "validation": {
            "split": "A_valid",
            "rows": len(valid),
            "ids_sha256": valid.ids_sha256,
            "diagnostic_only": True,
        },
        "BCD_rows_before_frozen_evaluation": 0,
    }
    result = fit_phase(
        clip,
        train,
        recipe,
        "ft",
        root / arm / "ft",
        validation=valid,
        initialization=initial,
        provenance=provenance,
    )
    print(json.dumps({"status": result["status"], "out": str(root / arm / "ft")}), flush=True)


def run_evaluate(
    config_path: Path, config: dict[str, Any], recipe: Recipe, arm: str, gpu_uuid: str
) -> None:
    root = Path(config["output_root"])
    ft_dir = root / arm / "ft"
    receipt = _read_json(ft_dir / "complete.json")
    history = _read_json(ft_dir / "history.json")
    validate_ft_closure(receipt, history, arm)
    current_sources = source_receipt(config_path)
    if (
        receipt["provenance"]["config"] != current_sources["config"]
        or receipt["provenance"]["sources"] != current_sources["sources"]
    ):
        raise ValueError("Frozen FT source/config SHA differs from evaluation source")
    weights = ft_dir / "ft_state.pt"
    if sha256_file(weights) != receipt["products"]["ft_state.pt"]["sha256"]:
        raise ValueError("Frozen FT weight SHA mismatch")
    clip, initial = build_matched_arm(arm, recipe.seed, config["dataset"]["model_image_side"])
    assert_initializer_parity((initial, receipt["initialization"]), (arm, arm))
    clip.downstream.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True), strict=True
    )
    clip.to(torch.device(recipe.device))
    transform = _load_preprocessing(ft_dir / "preprocessing.json")
    output = root / arm / "bcd"
    if output.exists():
        raise ValueError("BCD output already exists; refusing to overwrite it")
    evaluated = _evaluate_cohorts(
        clip, config, recipe, transform, output, torch.device(recipe.device), smoke=False
    )
    result = {
        "status": "COMPLETE_FROZEN_BCD_HISTORICALLY_EXPOSED",
        "arm": arm,
        "selection": "final_epoch_40",
        "frozen_weights": {"path": str(weights), "sha256": sha256_file(weights)},
        "ft_completion_sha256": sha256_file(ft_dir / "complete.json"),
        "config": current_sources["config"],
        "sources": current_sources["sources"],
        "initialization": initial,
        "metrics": evaluated["metrics"],
        "products": evaluated["products"],
        "BCD_used_for_training_or_selection": False,
        "benchmark_status": "historically_exposed_development_screen",
    }
    write_json(output / "complete.json", result)
    print(json.dumps({"status": result["status"], "out": str(output)}), flush=True)


def run_audit(config_path: Path, config: dict[str, Any], recipe: Recipe) -> None:
    root = Path(config["output_root"])
    current_sources = source_receipt(config_path)
    train_manifest, valid_manifest = _a_manifests(config)
    manifests = {split: _manifest_for(config, split) for split in ("B", "C", "D")}
    initializations: dict[str, Any] = {}
    report: dict[str, Any] = {
        "status": "PASS",
        "audit": "independent_saved_pdf_and_raw_catalogue_last_row_wins",
        "arms": {},
        "config": current_sources["config"],
        "sources": current_sources["sources"],
        "cohorts": {
            "A_train": len(train_manifest),
            "A_valid": len(valid_manifest),
            **{split: len(value) for split, value in manifests.items()},
        },
        "BCD_status": "historically_exposed_development_screen_no_tuning",
    }
    for arm in ARMS:
        ft_dir = root / arm / "ft"
        ft = _read_json(ft_dir / "complete.json")
        history = _read_json(ft_dir / "history.json")
        validate_ft_closure(ft, history, arm)
        initializations[arm] = ft["initialization"]
        if (
            ft["provenance"]["config"] != current_sources["config"]
            or ft["provenance"]["sources"] != current_sources["sources"]
        ):
            raise ValueError(f"Source/config SHA audit failed for {arm}")
        weights = ft_dir / "ft_state.pt"
        if sha256_file(weights) != ft["products"]["ft_state.pt"]["sha256"]:
            raise ValueError(f"FT weight SHA audit failed for {arm}")
        if ft["ids_sha256"] != data_module.ids_digest(train_manifest.ids):
            raise ValueError(f"FT train IDs audit failed for {arm}")
        if ARMS[arm]["ssl"]:
            ssl_dir = root / arm / "ssl"
            ssl = _read_json(ssl_dir / "complete.json")
            validate_ssl_closure(ssl, arm)
            assert_initializer_parity((ft["initialization"], ssl["initialization"]), (arm, arm))
            if sha256_file(ssl_dir / "clip_state.pt") != ssl["products"]["clip_state.pt"]["sha256"]:
                raise ValueError(f"SSL weight SHA audit failed for {arm}")
            if ssl["ids_sha256"] != data_module.ids_digest(train_manifest.ids):
                raise ValueError(f"SSL IDs are not exactly A fit IDs for {arm}")
            if sha256_file(ssl_dir / "preprocessing.json") != sha256_file(
                ft_dir / "preprocessing.json"
            ):
                raise ValueError(f"SSL/FT preprocessing mismatch for {arm}")
        with np.load(ft_dir / "cohort_ids.npz", allow_pickle=False) as saved_ids:
            if not np.array_equal(saved_ids["object_id"], train_manifest.ids):
                raise ValueError(f"Saved FT IDs differ from frozen A fit split for {arm}")
        valid_pdf = ft_dir / "valid_pdf.npz"
        valid_metrics = _read_json(ft_dir / "valid_pdf_metrics.json")
        if valid_manifest.z is None:
            raise ValueError("Validation labels are missing during audit")
        valid_audit = audit_saved_pdf(
            valid_pdf, valid_manifest.ids, valid_manifest.z, valid_metrics
        )
        if sha256_file(valid_pdf) != ft["products"]["valid_pdf.npz"]["sha256"]:
            raise ValueError(f"Validation PDF SHA audit failed for {arm}")
        evaluation = _read_json(root / arm / "bcd" / "complete.json")
        if evaluation["status"] != "COMPLETE_FROZEN_BCD_HISTORICALLY_EXPOSED" or evaluation[
            "frozen_weights"
        ]["sha256"] != sha256_file(weights):
            raise ValueError(f"Frozen BCD closure audit failed for {arm}")
        bcd_metrics: dict[str, Any] = {}
        for split, manifest in manifests.items():
            path = root / arm / "bcd" / f"{split}_pdf.npz"
            stored = _read_json(root / arm / "bcd" / f"{split}_pdf_metrics.json")
            if manifest.z is None:
                raise ValueError(f"{split} labels are missing during audit")
            bcd_metrics[split] = audit_saved_pdf(path, manifest.ids, manifest.z, stored)
            if sha256_file(path) != evaluation["products"][path.name]["sha256"]:
                raise ValueError(f"{arm}/{split} PDF SHA audit failed")
        report["arms"][arm] = {
            "initialization": ft["initialization"],
            "ssl": None
            if not ARMS[arm]["ssl"]
            else {
                "epochs": 12,
                "closure": "PASS",
                "weights_sha256": sha256_file(root / arm / "ssl" / "clip_state.pt"),
            },
            "ft": {
                "epochs": 40,
                "steps": ft["steps"],
                "selection": ft["selection"],
                "weights_sha256": sha256_file(weights),
            },
            "valid": valid_audit,
            "BCD": bcd_metrics,
        }
    assert_initializer_parity(
        (initializations["r_random"], initializations["r_clip"]),
        ("r_random", "r_clip"),
    )
    assert_initializer_parity(
        (initializations["c_random"], initializations["c_clip_random"]),
        ("c_random", "c_clip_random"),
    )
    report["initial_hash_parity"] = {
        "r_random__r_clip": "PASS",
        "c_random__c_clip_random": "PASS",
    }
    write_json(root / "audit" / "independent_audit.json", report)
    print(
        json.dumps({"status": "PASS", "out": str(root / "audit" / "independent_audit.json")}),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("command", choices=("smoke", "ssl", "ft", "evaluate", "audit"))
    args = parser.parse_args()
    config, recipe = read_config(args.config)
    if args.command != "audit" and args.arm is None:
        raise ValueError("--arm is required for smoke/ssl/ft/evaluate")
    if sys.platform != "linux" or not torch.cuda.is_available():
        raise ValueError("The scientific runner requires the admitted Linux GPU server")
    root = Path(config["output_root"]).resolve()
    experiment_parent = Path(os.environ.get("ASTRO_EXPERIMENT_ROOT", "experiments")).resolve()
    if not root.is_relative_to(experiment_parent) or root == experiment_parent:
        raise ValueError("Outputs must be isolated under the experiment directory")
    torch.set_num_threads(config["cpu_threads"])
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    if uuid != args.gpu_uuid:
        raise ValueError(f"Visible GPU UUID {uuid} does not match admitted {args.gpu_uuid}")
    torch.cuda.set_per_process_memory_fraction(config["gpu_memory_fraction"], device)
    if args.command == "audit":
        run_audit(args.config, config, recipe)
    elif args.command == "smoke":
        assert args.arm is not None
        run_smoke(args.config, config, recipe, args.arm, uuid)
    elif args.command == "ssl":
        assert args.arm is not None
        run_ssl(args.config, config, recipe, args.arm, uuid)
    elif args.command == "ft":
        assert args.arm is not None
        run_ft(args.config, config, recipe, args.arm, uuid)
    else:
        assert args.arm is not None
        run_evaluate(args.config, config, recipe, args.arm, uuid)


if __name__ == "__main__":
    main()
