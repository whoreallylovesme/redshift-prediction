from __future__ import annotations

import torch
from torch import Tensor, nn

from lib.models.nn.encoders import declared_mask, finite_observations
from lib.utils.utils import check
from photoz.models.nn.euclid_clip import BinNet


def _prepare_image(image: Tensor, image_available: Tensor | None) -> tuple[Tensor, Tensor]:
    check(
        image.ndim == 4 and image.shape[1:] == (12, 64, 64),
        "image must be Bx12x64x64",
    )
    batch = len(image)
    declared = declared_mask(image_available, batch, image.device)
    native = image[:, 8:12].detach()
    check(
        bool(torch.isfinite(native[declared]).all())
        and bool(torch.isin(native[declared], native.new_tensor([0.0, 1.0])).all()),
        "image pixel mask must be binary for a present image",
    )
    mask = (native > 0.5) & declared[:, None, None, None]
    available = mask.flatten(1).any(1)
    clean = finite_observations(image[:, :8], torch.cat((mask, mask), 1))
    clean = torch.cat((clean, mask.to(clean.dtype)), 1)
    return clean, available


def _scatter_features(
    reference: Tensor, batch: int, active: Tensor, active_features: Tensor
) -> Tensor:
    features = reference.new_zeros((batch, active_features.shape[1]))
    return features.index_copy(0, active, active_features)


class ImageOnlyViT(nn.Module):
    def __init__(self, depth: int = 6) -> None:
        nn.Module.__init__(self)
        check(depth >= 1, "depth must be positive")
        self.patch = nn.Conv2d(12, 192, kernel_size=8, stride=8)
        self.cls_token = nn.Parameter(torch.empty(1, 1, 192))
        self.position = nn.Parameter(torch.empty(1, 65, 192))
        layer = nn.TransformerEncoderLayer(
            d_model=192,
            nhead=6,
            dim_feedforward=768,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(192)
        self.projection = nn.Linear(192, 256)
        self.head = nn.Sequential(
            nn.Linear(257, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 200),
        )
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, image: Tensor, image_available: Tensor | None = None) -> Tensor:
        clean, available = _prepare_image(image, image_available)
        batch = len(image)
        active = torch.nonzero(available, as_tuple=False).flatten()
        if len(active):
            tokens = self.patch(clean[active]).flatten(2).transpose(1, 2)
            cls = self.cls_token.expand(len(active), -1, -1)
            tokens = torch.cat((cls, tokens), dim=1) + self.position
            encoded = self.norm(self.encoder(tokens)[:, 0])
            projected = self.projection(encoded)
            features = _scatter_features(self.projection.weight, batch, active, projected)
        else:
            features = self.projection.weight.new_zeros((batch, 256))
        availability = available[:, None].to(features.dtype)
        logits: Tensor = self.head(torch.cat((features, availability), dim=1))
        return logits


class ViTImageOnlyBinNet(ImageOnlyViT, BinNet):
    def forward(
        self,
        image: Tensor,
        image_available: Tensor | None = None,
        *,
        table_values: Tensor | None = None,
        table_mask: Tensor | None = None,
        table_descriptor: Tensor | None = None,
        table_available: Tensor | None = None,
    ) -> Tensor:
        _ = table_values, table_mask, table_descriptor, table_available
        return super().forward(image, image_available)
