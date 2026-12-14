from __future__ import annotations

import torch
from torch import Tensor, nn

from lib.utils.utils import check
from photoz.models.nn.euclid_vit import ImageOnlyViT, _prepare_image, _scatter_features

__all__ = ["BandAwareViT", "ImageOnlyViT"]


class BandAwareViT(nn.Module):
    def __init__(self, depth: int = 4) -> None:
        super().__init__()
        check(depth >= 1, "depth must be positive")
        self.patch = nn.ModuleList(
            [nn.Conv2d(3, 192, kernel_size=8, stride=8) for _ in range(4)]
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, 192))
        self.band_embedding = nn.Parameter(torch.empty(1, 4, 1, 192))
        self.position = nn.Parameter(torch.empty(1, 64, 192))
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
        nn.init.normal_(self.band_embedding, std=0.02)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, image: Tensor, image_available: Tensor | None = None) -> Tensor:
        clean, available = _prepare_image(image, image_available)
        batch = len(image)
        active = torch.nonzero(available, as_tuple=False).flatten()
        if len(active):
            active_clean = clean[active]
            tokens = torch.cat(
                [
                    stem(active_clean[:, [band, band + 4, band + 8]]).flatten(2).transpose(1, 2)
                    for band, stem in enumerate(self.patch)
                ],
                dim=1,
            ).reshape(len(active), 4, 64, 192)
            tokens = tokens + self.band_embedding + self.position.unsqueeze(1)
            cls = self.cls_token.expand(len(active), -1, -1)
            tokens = torch.cat((cls, tokens.flatten(1, 2)), dim=1)
            encoded = self.norm(self.encoder(tokens)[:, 0])
            projected = self.projection(encoded)
            features = _scatter_features(self.projection.weight, batch, active, projected)
        else:
            features = self.projection.weight.new_zeros((batch, 256))
        availability = available[:, None].to(features.dtype)
        logits: Tensor = self.head(torch.cat((features, availability), dim=1))
        return logits
