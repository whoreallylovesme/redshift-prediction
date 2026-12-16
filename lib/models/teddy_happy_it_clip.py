from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from lib.models.capsnet_dey_latent import DeyLatentCapsNet

FEATURE_DIM = 256
N_BINS = 200
ARMS: dict[str, dict[str, Any]] = {
    "r_random": {"encoder": "resnet6", "ssl": False},
    "r_clip": {"encoder": "resnet6", "ssl": True},
    "c_random": {"encoder": "dey_latent6", "ssl": False},
    "c_clip_random": {"encoder": "dey_latent6", "ssl": True},
}


def reset_rng(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def state_digest(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def masked_symmetric_info_nce(
    image: Tensor,
    table: Tensor,
    image_available: Tensor,
    table_available: Tensor,
    object_ids: Sequence[int | str],
    temperature: float = 0.1,
) -> tuple[Tensor, dict[str, int]]:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("InfoNCE temperature must be finite and positive")
    ids = list(object_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("CLIP batch IDs must be nonempty and unique")
    if image.ndim != 2 or table.shape != image.shape or len(image) != len(ids):
        raise ValueError("I/T embeddings must have matching shape (batch, dimension)")
    if not image.is_floating_point() or image.dtype != table.dtype or image.device != table.device:
        raise ValueError("I/T embeddings require matching floating dtype and device")
    for mask in (image_available, table_available):
        if mask.shape != (len(ids),) or mask.dtype != torch.bool or mask.device != image.device:
            raise ValueError("Availability masks must be boolean batch vectors on device")
    overlap = image_available & table_available
    count = int(overlap.sum())
    if count < 2:
        raise ValueError("Masked I/T InfoNCE requires at least two paired objects")
    measured_i = image[image_available]
    measured_t = table[table_available]
    if (
        not torch.isfinite(measured_i).all()
        or not torch.isfinite(measured_t).all()
        or (measured_i.norm(dim=1) == 0).any()
        or (measured_t.norm(dim=1) == 0).any()
    ):
        raise ValueError("Available CLIP embeddings must be finite and nonzero")
    zi = F.normalize(image[overlap], dim=1)
    zt = F.normalize(table[overlap], dim=1)
    logits = zi @ zt.T / temperature
    target = torch.arange(count, device=image.device)
    loss = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
    return loss, {"I__T": count}


@dataclass
class EncodedModality:
    features: Tensor
    available: Tensor


@dataclass
class EncodedIT:
    image: EncodedModality
    table: EncodedModality

    @property
    def available(self) -> Tensor:
        return self.image.available | self.table.available


def _availability(value: Tensor | None, batch: int, device: torch.device) -> Tensor:
    if value is None:
        return torch.ones(batch, dtype=torch.bool, device=device)
    if value.shape != (batch,) or value.dtype != torch.bool or value.device != device:
        raise ValueError("Declared availability must be a boolean batch vector on device")
    return value


def _clean_image(
    image: Tensor, image_available: Tensor | None, image_side: int
) -> tuple[Tensor, Tensor]:
    if image.ndim != 4 or image.shape[1:] != (6, image_side, image_side):
        raise ValueError(f"Images must have shape Bx6x{image_side}x{image_side}")
    declared = _availability(image_available, len(image), image.device)
    finite = torch.isfinite(image)
    observed = finite & declared[:, None, None, None]
    available = observed.flatten(1).any(1)
    clean = torch.where(observed, image, torch.zeros((), device=image.device, dtype=image.dtype))
    return clean, available


def _scatter(features: Tensor, active: Tensor, batch: int) -> Tensor:
    return features.new_zeros((batch, FEATURE_DIM)).index_copy(0, active, features)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.GroupNorm(8, out_channels),
            )
        )

    def forward(self, value: Tensor) -> Tensor:
        hidden = F.relu(self.norm1(self.conv1(value)))
        return F.relu(self.norm2(self.conv2(hidden)) + self.shortcut(value))


class ResNet6Encoder(nn.Module):
    def __init__(self, image_side: int = 64) -> None:
        super().__init__()
        self.image_side = image_side
        self.stem = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.ReLU()
        )
        blocks: list[nn.Module] = []
        previous = 32
        for width in (32, 64, 128, 256):
            blocks.extend(
                [
                    ResidualBlock(previous, width, 1 if width == 32 else 2),
                    ResidualBlock(width, width),
                ]
            )
            previous = width
        self.blocks = nn.Sequential(*blocks)

    def forward(self, image: Tensor, image_available: Tensor | None = None) -> EncodedModality:
        clean, available = _clean_image(image, image_available, self.image_side)
        active = torch.nonzero(available, as_tuple=False).flatten()
        if not len(active):
            return EncodedModality(image.new_zeros((len(image), FEATURE_DIM)), available)
        hidden = self.blocks(self.stem(clean[active]))
        features = F.adaptive_avg_pool2d(hidden, 1).flatten(1)
        return EncodedModality(_scatter(features, active, len(image)), available)


class DeyLatent6Encoder(nn.Module):
    def __init__(self, image_side: int = 64) -> None:
        super().__init__()
        if image_side != 64:
            raise ValueError("DeyLatent6 operates on the configured 64-pixel model crop")
        self.image_side = image_side
        self.dey = DeyLatentCapsNet(latent_capsules=3, dim_capsule=16, routings=3, in_channels=6)
        self.adapter = nn.Sequential(
            nn.Linear(80, FEATURE_DIM), nn.GELU(), nn.Linear(FEATURE_DIM, FEATURE_DIM)
        )

    def forward(self, image: Tensor, image_available: Tensor | None = None) -> EncodedModality:
        clean, available = _clean_image(image, image_available, self.image_side)
        active = torch.nonzero(available, as_tuple=False).flatten()
        if not len(active):
            return EncodedModality(image.new_zeros((len(image), FEATURE_DIM)), available)
        _z, _probs, _reconstruction, digit, latent = self.dey.full_capsule_features(clean[active])
        features = self.adapter(torch.cat((digit, latent), dim=1))
        return EncodedModality(_scatter(features, active, len(image)), available)


class TableEncoder5(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(10, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, FEATURE_DIM),
        )

    def forward(
        self,
        table_values: Tensor,
        table_mask: Tensor,
        table_available: Tensor | None = None,
    ) -> EncodedModality:
        if table_values.ndim != 2 or table_values.shape[1] != 5:
            raise ValueError("Table values must have shape Bx5")
        if (
            table_mask.shape != table_values.shape
            or table_mask.dtype != torch.bool
            or table_mask.device != table_values.device
        ):
            raise ValueError("Table missingness mask must be boolean Bx5 on device")
        declared = _availability(table_available, len(table_values), table_values.device)
        observed = table_mask & declared[:, None]
        available = observed.any(1)
        if not torch.isfinite(table_values).all():
            raise ValueError("Table values must be finite after frozen train-only imputation")
        clean = table_values
        active = torch.nonzero(available, as_tuple=False).flatten()
        if not len(active):
            return EncodedModality(
                table_values.new_zeros((len(table_values), FEATURE_DIM)), available
            )
        inputs = torch.cat((clean[active], observed[active].to(clean.dtype)), dim=1)
        features = self.network(inputs)
        return EncodedModality(_scatter(features, active, len(table_values)), available)


class DownstreamIT(nn.Module):
    def __init__(self, encoder: str = "resnet6", image_side: int = 64) -> None:
        super().__init__()
        if encoder == "resnet6":
            self.image_encoder: nn.Module = ResNet6Encoder(image_side)
        elif encoder == "dey_latent6":
            self.image_encoder = DeyLatent6Encoder(image_side)
        else:
            raise ValueError(f"Unknown six-channel encoder {encoder}")
        self.table_encoder = TableEncoder5()
        self.photoz_head = nn.Sequential(
            nn.Linear(2 * FEATURE_DIM + 2, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, N_BINS),
        )

    def encode(
        self,
        *,
        image: Tensor,
        table_values: Tensor,
        table_mask: Tensor,
        image_available: Tensor | None = None,
        table_available: Tensor | None = None,
    ) -> EncodedIT:
        image_encoded = self.image_encoder(image, image_available)
        table_encoded = self.table_encoder(table_values, table_mask, table_available)
        if len(image_encoded.features) != len(table_encoded.features):
            raise ValueError("Image and table batches are not aligned")
        return EncodedIT(image_encoded, table_encoded)

    def predict_encoded(self, encoded: EncodedIT) -> Tensor:
        inputs = torch.cat(
            (
                encoded.image.features,
                encoded.table.features,
                encoded.image.available[:, None].to(encoded.image.features.dtype),
                encoded.table.available[:, None].to(encoded.table.features.dtype),
            ),
            dim=1,
        )
        logits = self.photoz_head(inputs)
        return torch.where(encoded.available[:, None], logits, torch.zeros_like(logits))

    def forward(
        self,
        *,
        image: Tensor,
        table_values: Tensor,
        table_mask: Tensor,
        image_available: Tensor | None = None,
        table_available: Tensor | None = None,
    ) -> Tensor:
        return self.predict_encoded(
            self.encode(
                image=image,
                table_values=table_values,
                table_mask=table_mask,
                image_available=image_available,
                table_available=table_available,
            )
        )


class ProjectionHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(FEATURE_DIM, FEATURE_DIM), nn.GELU(), nn.Linear(FEATURE_DIM, 128)
        )

    def forward(self, encoded: EncodedModality) -> Tensor:
        projected = F.normalize(self.network(encoded.features), dim=1, eps=1e-6)
        return torch.where(encoded.available[:, None], projected, torch.zeros_like(projected))


class ITCLIP(nn.Module):
    def __init__(self, downstream: DownstreamIT, temperature: float = 0.1) -> None:
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("InfoNCE temperature must be positive")
        self.downstream = downstream
        self.projectors = nn.ModuleDict({name: ProjectionHead() for name in ("I", "T")})
        self.temperature = temperature

    def ssl_parameters(self) -> list[nn.Parameter]:
        modules = (
            self.downstream.image_encoder,
            self.downstream.table_encoder,
            self.projectors,
        )
        return [parameter for module in modules for parameter in module.parameters()]

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, int]]:
        encoded = self.downstream.encode(
            image=batch["image"],
            table_values=batch["table_values"],
            table_mask=batch["table_mask"],
            image_available=batch["image_available"],
            table_available=batch["table_available"],
        )
        image = self.projectors["I"](encoded.image)
        table = self.projectors["T"](encoded.table)
        ids = batch["object_id"].detach().cpu().tolist()
        return masked_symmetric_info_nce(
            image,
            table,
            encoded.image.available,
            encoded.table.available,
            ids,
            self.temperature,
        )


def build_matched_arm(
    arm: str, seed: int = 200, image_side: int = 64
) -> tuple[ITCLIP, dict[str, object]]:
    if arm not in ARMS:
        raise ValueError(f"Unknown matched arm {arm}")
    reset_rng(seed)
    downstream = DownstreamIT(ARMS[arm]["encoder"], image_side)
    initial_downstream = state_digest(downstream.state_dict())
    initial_image = state_digest(downstream.image_encoder.state_dict())
    initial_table = state_digest(downstream.table_encoder.state_dict())
    initial_head = state_digest(downstream.photoz_head.state_dict())
    reset_rng(seed + 1000)
    clip = ITCLIP(downstream)
    receipt: dict[str, object] = {
        "arm": arm,
        "encoder": ARMS[arm]["encoder"],
        "seed": seed,
        "initial_downstream_sha256": initial_downstream,
        "initial_image_sha256": initial_image,
        "initial_table_sha256": initial_table,
        "initial_head_sha256": initial_head,
        "initial_projectors_sha256": state_digest(clip.projectors.state_dict()),
        "dey_checkpoint": None,
        "ssl_enabled": ARMS[arm]["ssl"],
        "BCD_used_for_initialization": False,
    }
    return clip, receipt
