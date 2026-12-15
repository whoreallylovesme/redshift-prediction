from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import yaml
from sklearn.model_selection import train_test_split
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ExponentialLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from lib.models.nn.capsnet import CapsNet, margin_loss
from photoz.targets import logistic_to_z, z_to_logistic

MODEL_NAMES = ("convnext_tiny", "efficientnet_b0", "vit_tiny", "capsnet6ch")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def photoz_metrics(
    z_spec: npt.NDArray[np.floating], z_pred: npt.NDArray[np.floating]
) -> dict[str, float | int]:
    true = np.asarray(z_spec, dtype=np.float64)
    pred = np.asarray(z_pred, dtype=np.float64)
    if true.shape != pred.shape or true.ndim != 1 or len(true) == 0:
        raise ValueError("z_spec and z_pred must be non-empty one-dimensional arrays of equal size")
    if not np.isfinite(true).all() or not np.isfinite(pred).all() or (true <= -1).any():
        raise ValueError("Non-finite predictions or invalid z_spec")
    delta = (pred - true) / (1.0 + true)
    bias = float(np.median(delta))
    outliers = np.abs(delta) >= 0.15
    return {
        "n": len(true),
        "nmad_1_4826": float(1.4826 * np.median(np.abs(delta - bias))),
        "bias": bias,
        "outlier_fraction": float(np.mean(outliers)),
        "outlier_percent": float(100.0 * np.mean(outliers)),
        "outlier_count": int(outliers.sum()),
    }


def make_split_indices(
    size: int, train_ratio: float, seed: int
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    indices = np.arange(size, dtype=np.int64)
    train, val = train_test_split(indices, train_size=train_ratio, random_state=seed)
    return np.asarray(train, dtype=np.int64), np.asarray(val, dtype=np.int64)


def compute_normalizer(
    images: npt.NDArray[np.float32],
    indices: npt.NDArray[np.integer],
    mode: str,
    sample_size: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    if len(indices) == 0 or sample_size < 1:
        raise ValueError("Normalizer requires train indices and a positive sample size")
    rng = np.random.default_rng(seed)
    chosen = np.asarray(indices)[
        rng.choice(len(indices), size=min(sample_size, len(indices)), replace=False)
    ]
    channels = images.shape[1]
    pixels = np.empty((len(chosen) * images.shape[2] * images.shape[3], channels), dtype=np.float32)
    position = 0
    for index in chosen:
        values = np.asarray(images[int(index)], dtype=np.float32).reshape(channels, -1).T
        pixels[position : position + len(values)] = values
        position += len(values)
    if mode == "standard":
        mean = pixels.mean(axis=0, dtype=np.float64)
        std = pixels.std(axis=0, dtype=np.float64)
        std = np.where(std > 1e-8, std, 1.0)
        return {
            "mode": mode,
            "mean": mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
            "sample_size": len(chosen),
            "seed": seed,
            "train_only": True,
        }
    if mode == "quantile":
        median = np.median(pixels, axis=0)
        q99 = np.quantile(pixels, 0.99, axis=0)
        scale = np.where(q99 - median > 1e-8, q99 - median, 1.0)
        return {
            "mode": mode,
            "median": median.astype(np.float32).tolist(),
            "q99": q99.astype(np.float32).tolist(),
            "scale": scale.astype(np.float32).tolist(),
            "target_scale": 0.05,
            "sample_size": len(chosen),
            "seed": seed,
            "train_only": True,
        }
    raise ValueError(f"Unknown normalizer mode: {mode}")


def build_model(architecture: str, in_channels: int, pretrained: bool = True) -> nn.Module:
    if architecture == "convnext_tiny":
        return cast(
            nn.Module,
            timm.create_model(
                "convnext_tiny",
                pretrained=pretrained,
                in_chans=in_channels,
                num_classes=1,
                drop_rate=0.2,
            ),
        )
    if architecture == "vit_tiny":
        return cast(
            nn.Module,
            timm.create_model(
                "vit_tiny_patch16_224",
                pretrained=pretrained,
                in_chans=in_channels,
                num_classes=1,
            ),
        )
    if architecture == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = efficientnet_b0(weights=weights)
        old_conv = model.features[0][0]
        new_conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight
            for channel in range(3, in_channels):
                new_conv.weight[:, channel] = old_conv.weight.mean(dim=1)
        model.features[0][0] = new_conv
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )
        return cast(nn.Module, model)
    raise ValueError(f"Unknown generic architecture: {architecture}")


def seed_worker(worker_id: int) -> None:
    del worker_id
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


class TeddyArrayDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        images: npt.NDArray[np.float32],
        indices: npt.NDArray[np.int64],
        z_spec: npt.NDArray[np.float32],
        morphology: npt.NDArray[np.float32],
        normalizer: dict[str, Any],
        architecture: str,
        augment: bool,
        physics_augment: bool = False,
    ) -> None:
        self.images = images
        self.indices = indices
        self.z_spec = z_spec
        self.morphology = morphology
        self.normalizer = normalizer
        self.architecture = architecture
        self.augment = augment
        self.physics_augment = physics_augment
        self.channels = 6 if architecture == "capsnet6ch" else 4

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = int(self.indices[position])
        image = np.array(self.images[index, : self.channels], dtype=np.float32, copy=True)
        label = float(self.z_spec[index])
        if self.augment and self.physics_augment and np.random.rand() < 0.4:
            augmented_z = label + float(np.random.uniform(0.0, 0.5))
            image *= float(((1.0 + label) / (1.0 + augmented_z)) ** 4)
            label = augmented_z
        tensor = torch.from_numpy(image)
        if self.architecture == "capsnet6ch":
            start = (tensor.shape[-1] - 64) // 2
            tensor = tensor[:, start : start + 64, start : start + 64]
        else:
            tensor = F.interpolate(
                tensor.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
            ).squeeze(0)
        if self.normalizer["mode"] == "standard":
            mean = torch.tensor(self.normalizer["mean"][: self.channels], dtype=torch.float32)
            std = torch.tensor(self.normalizer["std"][: self.channels], dtype=torch.float32)
            tensor = (tensor - mean[:, None, None]) / (std[:, None, None] + 1e-8)
        else:
            median = torch.tensor(self.normalizer["median"], dtype=torch.float32)
            scale = torch.tensor(self.normalizer["scale"], dtype=torch.float32)
            target_scale = float(self.normalizer["target_scale"])
            tensor = (tensor - median[:, None, None]) / scale[:, None, None] * target_scale
        if self.augment:
            if self.architecture == "capsnet6ch":
                draw = np.random.rand()
                if draw < 0.67:
                    k = np.random.randint(0, 4)
                    if k:
                        tensor = torch.rot90(tensor, k, dims=(1, 2))
                elif draw < 1.0:
                    tensor = torch.flip(tensor, dims=(int(np.random.randint(1, 3)),))
            else:
                if np.random.rand() > 0.5:
                    tensor = torch.flip(tensor, dims=(1,))
                if np.random.rand() > 0.5:
                    tensor = torch.flip(tensor, dims=(2,))
                k = np.random.randint(0, 4)
                if k:
                    tensor = torch.rot90(tensor, k, dims=(1, 2))
        z = torch.tensor(label, dtype=torch.float32)
        morphology = torch.tensor(self.morphology[index], dtype=torch.float32)
        return tensor.contiguous(), z, morphology


def z_sample_weights(z_spec: npt.NDArray[np.float32], bins: int = 20) -> npt.NDArray[np.float64]:
    edges = np.linspace(float(z_spec.min()), float(z_spec.max()) + 1e-8, bins + 1)
    assignments = np.clip(np.digitize(z_spec, edges) - 1, 0, bins - 1)
    counts = np.bincount(assignments, minlength=bins).astype(np.float64)
    counts[counts == 0] = 1.0
    return (1.0 / counts)[assignments]


def make_loader(
    dataset: TeddyArrayDataset,
    batch_size: int,
    workers: int,
    seed: int,
    weighted: bool,
    train: bool,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    sampler = None
    if train and weighted:
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(z_sample_weights(dataset.z_spec[dataset.indices]))
            .double()
            .tolist(),
            num_samples=len(dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def load_split(data_root: Path, split: str) -> tuple[npt.NDArray[np.float32], pd.DataFrame]:
    receipt = cast(
        dict[str, Any], json.loads((data_root / f"teddy_{split}_receipt.json").read_text())
    )
    images = cast(
        npt.NDArray[np.float32],
        np.load(data_root / receipt["images"], mmap_mode="r", allow_pickle=False),
    )
    metadata = pd.read_parquet(data_root / receipt["metadata"])
    if (
        receipt["status"] != "COMPLETE"
        or len(images) != len(metadata)
        or len(images) != receipt["rows"]
    ):
        raise ValueError(f"Invalid or incomplete Teddy {split} data")
    if images.shape[1:] != (6, 112, 112) or images.dtype != np.dtype("<f4"):
        raise ValueError(f"Unexpected Teddy {split} array schema")
    if metadata["object_id"].duplicated().any():
        raise ValueError(f"Duplicate object_id in Teddy {split}")
    if not np.array_equal(metadata["array_index"].to_numpy(), np.arange(len(metadata))):
        raise ValueError(f"Invalid array_index in Teddy {split}")
    return images, metadata


def morphology_labels(metadata: pd.DataFrame, gz1_path: Path) -> npt.NDArray[np.float32]:
    gz1 = pd.read_parquet(gz1_path, columns=["objid", "gz_spiral", "gz_elliptical"])
    morphology: dict[int, float] = {}
    for row in gz1.itertuples(index=False):
        value = float("nan")
        if row.gz_spiral == 1:
            value = 1.0
        elif row.gz_elliptical == 1:
            value = 0.0
        morphology[int(row.objid)] = value
    return np.asarray(
        [morphology.get(int(object_id), float("nan")) for object_id in metadata["object_id"]],
        dtype=np.float32,
    )


def freeze_head(model: nn.Module, architecture: str) -> None:
    prefix = "classifier" if architecture == "efficientnet_b0" else "head"
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(prefix)


def generic_optimizer(
    model: nn.Module, architecture: str, lr: float, weight_decay: float, unfrozen: bool
) -> AdamW:
    prefix = "classifier" if architecture == "efficientnet_b0" else "head"
    if not unfrozen:
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        return AdamW(parameters, lr=lr, weight_decay=weight_decay)
    head = [parameter for name, parameter in model.named_parameters() if name.startswith(prefix)]
    rest = [
        parameter for name, parameter in model.named_parameters() if not name.startswith(prefix)
    ]
    return AdamW(
        [{"params": head, "lr": lr}, {"params": rest, "lr": lr / 10}],
        lr=lr,
        weight_decay=weight_decay,
    )


def generic_loss(prediction: torch.Tensor, target: torch.Tensor, alpha: float) -> torch.Tensor:
    loss = F.huber_loss(prediction, target, delta=0.1, reduction="none")
    return (loss * (1.0 + alpha * target)).mean()


def validate_gpu(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Scientific rerun requires CUDA")
    return {
        "visible_device_name": torch.cuda.get_device_name(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def write_a_split_ids(
    metadata: pd.DataFrame,
    train: npt.NDArray[np.int64],
    val: npt.NDArray[np.int64],
    path: Path,
) -> None:
    columns = ["object_id", "catalog_row", "split", "z_spec", "array_index"]
    train_frame = metadata.iloc[train][columns].copy()
    train_frame["role"] = "train"
    val_frame = metadata.iloc[val][columns].copy()
    val_frame["role"] = "validation"
    pd.concat([train_frame, val_frame], ignore_index=True).to_parquet(path, index=False)


def run_generic(config: dict[str, Any], config_path: Path, run_dir: Path, resume: bool) -> None:
    architecture = str(config["model"])
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config["math_threads"]))
    device = torch.device("cuda:0")
    gpu_info = validate_gpu(device)
    images, metadata = load_split(Path(config["data_root"]), "A")
    train_indices, val_indices = make_split_indices(
        len(metadata), float(config["train_ratio"]), seed
    )
    z_spec = metadata["z_spec"].to_numpy(dtype=np.float32)
    morphology = np.full(len(metadata), np.nan, dtype=np.float32)
    weights_dir = run_dir / "weights"
    resume_path = weights_dir / "resume.pt"
    if resume:
        if not resume_path.is_file():
            raise FileNotFoundError(f"No resumable checkpoint: {resume_path}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        weights_dir.mkdir()
        shutil.copyfile(config_path, run_dir / "config.yaml")
        write_a_split_ids(metadata, train_indices, val_indices, run_dir / "A_split_ids.parquet")
        normalizer = compute_normalizer(
            images,
            train_indices,
            mode="standard",
            sample_size=int(config["normalizer_sample_size"]),
            seed=seed,
        )
        atomic_json(run_dir / "normalizer.json", normalizer)
    normalizer = cast(dict[str, Any], json.loads((run_dir / "normalizer.json").read_text()))
    train_dataset = TeddyArrayDataset(
        images,
        train_indices,
        z_spec,
        morphology,
        normalizer,
        architecture,
        augment=True,
        physics_augment=bool(config["physics_augment"]),
    )
    val_dataset = TeddyArrayDataset(
        images, val_indices, z_spec, morphology, normalizer, architecture, augment=False
    )
    train_loader = make_loader(
        train_dataset,
        int(config["batch_size"]),
        int(config["loader_workers"]),
        seed,
        bool(config["weighted_sampling"]),
        train=True,
    )
    val_loader = make_loader(
        val_dataset,
        int(config["inference_batch_size"]),
        int(config["loader_workers"]),
        seed,
        False,
        train=False,
    )
    model = build_model(architecture, int(config["in_channels"]), pretrained=not resume).to(device)
    freeze_head(model, architecture)
    epochs = int(config["epochs"])
    freeze_epochs = int(config["freeze_epochs"])
    lr = float(config["lr"])
    weight_decay = float(config["weight_decay"])
    start_epoch = 0
    best_nmad = float("inf")
    best_epoch = -1
    optimizer = generic_optimizer(model, architecture, lr, weight_decay, unfrozen=False)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    if resume:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        start_epoch = int(checkpoint["epoch"]) + 1
        if start_epoch >= freeze_epochs:
            for parameter in model.parameters():
                parameter.requires_grad = True
            optimizer = generic_optimizer(model, architecture, lr, weight_decay, unfrozen=True)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs - freeze_epochs)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best_nmad = float(checkpoint["best_nmad"])
        best_epoch = int(checkpoint["best_epoch"])
    started = time.monotonic()
    for epoch in range(start_epoch, epochs):
        if epoch == freeze_epochs:
            for parameter in model.parameters():
                parameter.requires_grad = True
            optimizer = generic_optimizer(model, architecture, lr, weight_decay, unfrozen=True)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs - freeze_epochs)
        model.train()
        train_loss = 0.0
        train_batches = 0
        for images_batch, z_batch, _ in train_loader:
            images_batch = images_batch.to(device, non_blocking=True)
            z_batch = z_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(images_batch).squeeze(-1)
            loss = generic_loss(prediction, z_batch, float(config["z_weight_alpha"]))
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())
            train_batches += 1
            if train_batches % int(config["log_every_batches"]) == 0:
                print(
                    f"{architecture} epoch={epoch + 1}/{epochs} batch={train_batches} "
                    f"loss={train_loss / train_batches:.6f}",
                    flush=True,
                )
        scheduler.step()
        model.eval()
        val_predictions: list[npt.NDArray[np.float32]] = []
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for images_batch, z_batch, _ in val_loader:
                images_batch = images_batch.to(device, non_blocking=True)
                z_batch = z_batch.to(device, non_blocking=True)
                prediction = model(images_batch).squeeze(-1)
                loss = generic_loss(prediction, z_batch, float(config["z_weight_alpha"]))
                val_loss += float(loss.item())
                val_batches += 1
                val_predictions.append(prediction.cpu().numpy())
        predicted = np.concatenate(val_predictions)
        metrics = photoz_metrics(z_spec[val_indices], predicted)
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss / train_batches,
            "val_loss": val_loss / val_batches,
            "val": metrics,
            "lr": [group["lr"] for group in optimizer.param_groups],
        }
        with (run_dir / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        if metrics["nmad_1_4826"] < best_nmad:
            best_nmad = float(metrics["nmad_1_4826"])
            best_epoch = epoch
            atomic_torch_save(model.state_dict(), weights_dir / "best_model.pt")
        atomic_torch_save(model.state_dict(), weights_dir / "last_model.pt")
        atomic_torch_save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_nmad": best_nmad,
                "best_epoch": best_epoch,
            },
            resume_path,
        )
        print(
            f"{architecture} epoch={epoch + 1}/{epochs} val_nmad={best_nmad:.8f} "
            f"current={metrics['nmad_1_4826']:.8f}",
            flush=True,
        )
    atomic_json(
        run_dir / "fit_summary.json",
        {
            "status": "FIT_COMPLETE",
            "model": architecture,
            "best_epoch": best_epoch + 1,
            "best_val_nmad": best_nmad,
            "train_rows": len(train_indices),
            "validation_rows": len(val_indices),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "gpu": gpu_info,
            "fit_seconds_after_resume": time.monotonic() - started,
            "best_model_sha256": sha256_file(weights_dir / "best_model.pt"),
            "source_sha256": sha256_file(Path(__file__).resolve()),
            "config_sha256": sha256_file(config_path),
        },
    )
    model.load_state_dict(
        torch.load(weights_dir / "best_model.pt", map_location=device, weights_only=True)
    )
    predict_splits(model, config, normalizer, run_dir, device)


def capsule_predictions(
    model: CapsNet,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    stage: str,
    config: dict[str, Any],
    training: bool,
    optimizer: Adam | None,
) -> tuple[float, dict[str, float | int] | None]:
    model.train(training)
    total_loss = 0.0
    batches = 0
    true_values: list[npt.NDArray[np.float32]] = []
    predicted_values: list[npt.NDArray[np.float32]] = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images_batch, z_batch, morph_batch in loader:
            images_batch = images_batch.to(device, non_blocking=True)
            z_batch = z_batch.to(device, non_blocking=True)
            morph_batch = morph_batch.to(device, non_blocking=True)
            labeled = ~torch.isnan(morph_batch)
            true_class = torch.nan_to_num(morph_batch, nan=0.0).long()
            target_class = (
                torch.where(labeled, true_class, torch.full_like(true_class, -1))
                if training
                else torch.full_like(true_class, -1)
            )
            if training:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
            z_logistic, probabilities, reconstruction = model(
                images_batch, target_class=target_class
            )
            if labeled.any():
                one_hot = F.one_hot(true_class[labeled], num_classes=2).float()
                loss_margin = margin_loss(probabilities[labeled], one_hot)
            else:
                loss_margin = torch.zeros((), device=device)
            loss_reconstruction = F.mse_loss(reconstruction, images_batch)
            if stage == "B":
                z_clamped = z_batch.clamp(min=1e-5, max=float(config["z_max"]) - 1e-5)
                loss_redshift = F.mse_loss(
                    z_logistic, z_to_logistic(z_clamped, 0.0, float(config["z_max"]))
                )
            else:
                loss_redshift = torch.zeros((), device=device)
            loss = (
                loss_margin
                + float(config["lam_recon"]) * 6 * 64 * 64 * loss_reconstruction
                + float(config["lam_redshift"]) * loss_redshift
            )
            if training:
                loss.backward()
                assert optimizer is not None
                optimizer.step()
            total_loss += float(loss.item())
            batches += 1
            true_values.append(z_batch.detach().cpu().numpy())
            predicted_values.append(
                logistic_to_z(z_logistic.detach(), 0.0, float(config["z_max"])).cpu().numpy()
            )
    metrics = None
    if true_values:
        metrics = photoz_metrics(np.concatenate(true_values), np.concatenate(predicted_values))
    return total_loss / max(batches, 1), metrics


def run_capsnet(config: dict[str, Any], config_path: Path, run_dir: Path, resume: bool) -> None:
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config["math_threads"]))
    device = torch.device("cuda:0")
    gpu_info = validate_gpu(device)
    images, metadata = load_split(Path(config["data_root"]), "A")
    train_indices, val_indices = make_split_indices(
        len(metadata), float(config["train_ratio"]), seed
    )
    z_spec = metadata["z_spec"].to_numpy(dtype=np.float32)
    morphology = morphology_labels(metadata, Path(config["gz1_path"]))
    weights_dir = run_dir / "weights"
    resume_path = weights_dir / "resume.pt"
    if not resume:
        run_dir.mkdir(parents=True, exist_ok=False)
        weights_dir.mkdir()
        shutil.copyfile(config_path, run_dir / "config.yaml")
        write_a_split_ids(metadata, train_indices, val_indices, run_dir / "A_split_ids.parquet")
        normalizer = compute_normalizer(
            images[:, :, 24:88, 24:88],
            train_indices,
            mode="quantile",
            sample_size=int(config["normalizer_sample_size"]),
            seed=seed,
        )
        atomic_json(run_dir / "normalizer.json", normalizer)
    elif not resume_path.is_file():
        raise FileNotFoundError(f"No resumable checkpoint: {resume_path}")
    normalizer = cast(dict[str, Any], json.loads((run_dir / "normalizer.json").read_text()))
    train_dataset = TeddyArrayDataset(
        images, train_indices, z_spec, morphology, normalizer, "capsnet6ch", augment=True
    )
    val_dataset = TeddyArrayDataset(
        images, val_indices, z_spec, morphology, normalizer, "capsnet6ch", augment=False
    )
    train_loader = make_loader(
        train_dataset,
        int(config["batch_size"]),
        int(config["loader_workers"]),
        seed,
        bool(config["weighted_sampling"]),
        train=True,
    )
    val_loader = make_loader(
        val_dataset,
        int(config["inference_batch_size"]),
        int(config["loader_workers"]),
        seed,
        False,
        train=False,
    )
    model = CapsNet(in_channels=6, input_size=64, num_class=2, dim_capsule=16, routings=3).to(
        device
    )
    optimizer = Adam(model.parameters(), lr=float(config["lr"]))
    scheduler = ExponentialLR(optimizer, gamma=float(config["decay_rate"]))
    total_epochs = int(config["stage_a_epochs"]) + int(config["stage_b_epochs"])
    start_epoch = 0
    best_nmad = float("inf")
    best_epoch = -1
    best_margin = float("inf")
    if resume:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_nmad = float(checkpoint["best_nmad"])
        best_epoch = int(checkpoint["best_epoch"])
        best_margin = float(checkpoint["best_margin"])
    started = time.monotonic()
    for global_epoch in range(start_epoch, total_epochs):
        stage = "A" if global_epoch < int(config["stage_a_epochs"]) else "B"
        stage_epoch = (
            global_epoch + 1 if stage == "A" else global_epoch + 1 - int(config["stage_a_epochs"])
        )
        train_loss, _ = capsule_predictions(
            model, train_loader, device, stage, config, training=True, optimizer=optimizer
        )
        scheduler.step()
        val_loss, val_metrics = capsule_predictions(
            model, val_loader, device, stage, config, training=False, optimizer=None
        )
        assert val_metrics is not None
        record = {
            "stage": stage,
            "stage_epoch": stage_epoch,
            "global_epoch": global_epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val": val_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        with (run_dir / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        if stage == "A" and val_loss < best_margin:
            best_margin = val_loss
            atomic_torch_save(model.state_dict(), weights_dir / "stage_a_best.pt")
        if global_epoch + 1 == int(config["stage_a_epochs"]):
            atomic_torch_save(model.state_dict(), weights_dir / "stage_a_last.pt")
        if stage == "B" and val_metrics["nmad_1_4826"] < best_nmad:
            best_nmad = float(val_metrics["nmad_1_4826"])
            best_epoch = stage_epoch
            atomic_torch_save(model.state_dict(), weights_dir / "best_model.pt")
            atomic_torch_save(model.state_dict(), weights_dir / "stage_b_best.pt")
        atomic_torch_save(model.state_dict(), weights_dir / "last_model.pt")
        atomic_torch_save(model.state_dict(), weights_dir / "stage_b_last.pt")
        atomic_torch_save(
            {
                "epoch": global_epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_nmad": best_nmad,
                "best_epoch": best_epoch,
                "best_margin": best_margin,
            },
            resume_path,
        )
        print(
            f"capsnet6ch stage={stage} epoch={stage_epoch} "
            f"val_nmad={val_metrics['nmad_1_4826']:.8f}",
            flush=True,
        )
    atomic_json(
        run_dir / "fit_summary.json",
        {
            "status": "FIT_COMPLETE",
            "model": "capsnet6ch",
            "best_stage_b_epoch": best_epoch,
            "best_val_nmad": best_nmad,
            "train_rows": len(train_indices),
            "validation_rows": len(val_indices),
            "morphology_train_labeled": int(np.isfinite(morphology[train_indices]).sum()),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "gpu": gpu_info,
            "fit_seconds_after_resume": time.monotonic() - started,
            "best_model_sha256": sha256_file(weights_dir / "best_model.pt"),
            "source_sha256": sha256_file(Path(__file__).resolve()),
            "config_sha256": sha256_file(config_path),
        },
    )
    model.load_state_dict(
        torch.load(weights_dir / "best_model.pt", map_location=device, weights_only=True)
    )
    predict_splits(model, config, normalizer, run_dir, device)


def predict_splits(
    model: nn.Module,
    config: dict[str, Any],
    normalizer: dict[str, Any],
    run_dir: Path,
    device: torch.device,
) -> None:
    architecture = str(config["model"])
    model.eval()
    predictions_dir = run_dir / "predictions"
    predictions_dir.mkdir(exist_ok=True)
    metric_rows = []
    prediction_receipts = {}
    split_id_frames = [pd.read_parquet(run_dir / "A_split_ids.parquet")]
    for split in ("B", "C", "D"):
        images, metadata = load_split(Path(config["data_root"]), split)
        z_spec = metadata["z_spec"].to_numpy(dtype=np.float32)
        morphology = np.full(len(metadata), np.nan, dtype=np.float32)
        dataset = TeddyArrayDataset(
            images,
            np.arange(len(metadata), dtype=np.int64),
            z_spec,
            morphology,
            normalizer,
            architecture,
            augment=False,
        )
        loader = make_loader(
            dataset,
            int(config["inference_batch_size"]),
            int(config["loader_workers"]),
            int(config["seed"]),
            False,
            train=False,
        )
        values: list[npt.NDArray[np.float32]] = []
        with torch.no_grad():
            for images_batch, _, _ in loader:
                images_batch = images_batch.to(device, non_blocking=True)
                if architecture == "capsnet6ch":
                    z_logistic, _, _ = model(images_batch, target_class=None)
                    prediction = logistic_to_z(z_logistic, 0.0, float(config["z_max"]))
                else:
                    prediction = model(images_batch).squeeze(-1)
                values.append(prediction.cpu().numpy())
        z_pred = np.concatenate(values).astype(np.float64)
        output = metadata[["object_id", "catalog_row", "split", "z_spec", "array_index"]].copy()
        output["z_pred"] = z_pred
        path = predictions_dir / f"teddy_{split}.parquet"
        temporary = path.with_name(path.name + ".tmp")
        output.to_parquet(temporary, index=False)
        os.replace(temporary, path)
        metrics = photoz_metrics(z_spec.astype(np.float64), z_pred)
        metric_rows.append({"model": architecture, "split": split, **metrics})
        prediction_receipts[split] = {
            "rows": len(output),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "metrics": metrics,
        }
        evaluation_ids = output[
            ["object_id", "catalog_row", "split", "z_spec", "array_index"]
        ].copy()
        evaluation_ids["role"] = "evaluation"
        split_id_frames.append(evaluation_ids)
        print(f"PREDICTED {architecture} {split}: n={len(output)} {metrics}", flush=True)
        del loader, dataset, images
    pd.DataFrame(metric_rows).to_csv(run_dir / "metrics.csv", index=False)
    pd.concat(split_id_frames, ignore_index=True).to_parquet(
        run_dir / "split_ids.parquet", index=False
    )
    provenance = {
        "source_sha256": sha256_file(Path(__file__).resolve()),
        "capsnet_source_sha256": sha256_file(
            Path(cast(str, __import__("lib.models.nn.capsnet", fromlist=["capsnet"]).__file__))
        ),
        "config_sha256": sha256_file(run_dir / "config.yaml"),
        "data_manifest_sha256": sha256_file(Path(config["data_root"]) / "manifest.json"),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
    }
    atomic_json(run_dir / "source_manifest.json", provenance)
    atomic_json(
        run_dir / "run_summary.json",
        {
            "status": "COMPLETE",
            "model": architecture,
            "predictions": prediction_receipts,
            "provenance": provenance,
            "weights": {
                "best_model": "weights/best_model.pt",
                "sha256": sha256_file(run_dir / "weights/best_model.pt"),
            },
        },
    )
    if (run_dir / "weights/resume.pt").exists():
        (run_dir / "weights/resume.pt").unlink()
    print(f"RUN COMPLETE: {architecture}", flush=True)


def common_metrics(output_root: Path) -> None:
    per_model_frames = []
    common_rows = []
    audit: dict[str, Any] = {"models": list(MODEL_NAMES), "splits": {}}
    for model in MODEL_NAMES:
        per_model_frames.append(pd.read_csv(output_root / model / "metrics.csv"))
    for split in ("B", "C", "D"):
        frames = {
            model: pd.read_parquet(output_root / model / "predictions" / f"teddy_{split}.parquet")
            for model in MODEL_NAMES
        }
        common_ids: set[int] | None = None
        for frame in frames.values():
            if frame["object_id"].duplicated().any():
                raise ValueError(f"Duplicate predictions in {split}")
            ids = set(frame["object_id"].astype(int))
            common_ids = ids if common_ids is None else common_ids & ids
        assert common_ids is not None
        ordered_ids = np.asarray(sorted(common_ids), dtype=np.int64)
        reference = frames[MODEL_NAMES[0]].set_index("object_id")
        for model, frame in frames.items():
            indexed = frame.set_index("object_id")
            selected = indexed.loc[ordered_ids]
            reference_z = reference.loc[ordered_ids, "z_spec"].to_numpy(dtype=np.float64)
            if not np.allclose(
                selected["z_spec"].to_numpy(dtype=np.float64), reference_z, rtol=0, atol=1e-12
            ):
                raise ValueError(f"z_spec mismatch on common IDs: {model} {split}")
            metrics = photoz_metrics(reference_z, selected["z_pred"].to_numpy(dtype=np.float64))
            common_rows.append({"model": model, "split": split, **metrics})
        audit["splits"][split] = {
            "common_n": len(ordered_ids),
            "per_model_n": {model: len(frame) for model, frame in frames.items()},
        }
    pd.concat(per_model_frames, ignore_index=True).to_csv(
        output_root / "metrics_per_model.csv", index=False
    )
    pd.DataFrame(common_rows).to_csv(output_root / "metrics_common.csv", index=False)
    atomic_json(output_root / "common_metrics_audit.json", audit)
    print(pd.DataFrame(common_rows).to_string(index=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", required=True, type=Path)
    run_parser.add_argument("--resume", action="store_true")
    common_parser = subparsers.add_parser("common-metrics")
    common_parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "common-metrics":
        common_metrics(args.output_root)
        return
    config = cast(dict[str, Any], yaml.safe_load(args.config.read_text()))
    output_root = Path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / str(config["model"])
    if not args.resume and run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {run_dir}")
    if config["model"] == "capsnet6ch":
        run_capsnet(config, args.config, run_dir, args.resume)
    else:
        run_generic(config, args.config, run_dir, args.resume)


if __name__ == "__main__":
    main()
