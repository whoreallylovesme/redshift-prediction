from __future__ import annotations

import torch
from torch import nn

from lib.models.capsnet_dey_capacity import replace_capsule_capacity
from lib.models.capsnet_dey_variants import DeyReadoutCapsNet, flatten_caps, redshift_head
from lib.models.nn.capsnet import CapsuleLayer, mask_by_class


class DeyLatentCapsNet(DeyReadoutCapsNet):
    def __init__(
        self,
        latent_capsules: int = 4,
        dim_capsule: int = 16,
        routings: int = 3,
        latent_routings: int | None = None,
        in_channels: int = 4,
        spatial_caps: int = 32,
        late_atoms: int = 8,
    ) -> None:
        if latent_capsules <= 0:
            raise ValueError("Positive latent capsule count required")
        if latent_routings is not None and latent_routings <= 0:
            raise ValueError("Latent routing count must be positive")
        self.latent_routings = routings if latent_routings is None else latent_routings
        super().__init__(
            readout="both",
            in_channels=in_channels,
            input_size=64,
            dim_capsule=dim_capsule,
            routings=routings,
        )
        if spatial_caps != 32 or late_atoms != 8:
            replace_capsule_capacity(self, spatial_caps, late_atoms, routings)
        self.latent_capsules = latent_capsules
        self.latent_caps: nn.Module = CapsuleLayer(
            in_num_caps=spatial_caps * 80,
            in_dim_caps=late_atoms,
            num_caps=latent_capsules,
            dim_caps=dim_capsule,
            routings=self.latent_routings,
        )
        self.redshift = redshift_head(latent_capsules * dim_capsule)

    def full_capsule_features(
        self, x: torch.Tensor, target_class: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.bn1(torch.nn.functional.relu(self.conv1(x)))
        u = self.b1_down(h.unsqueeze(2))
        u = self.b1_b(self.b1_a(u)) + self.b1_skip(u)
        u = self.b2_down(u)
        u = self.b2_b(self.b2_a(u)) + self.b2_skip(u)
        u = self.b3_down(u)
        u = self.b3_b(self.b3_a(u)) + self.b3_skip(u)
        l1 = u
        u = self.b4_down(u)
        u = self.b4_b(self.b4_a(u)) + self.b4_skip(u)
        flat = torch.cat((flatten_caps(u), flatten_caps(l1)), dim=1)
        digit_caps = self.digit_caps(flat)
        probs = digit_caps.norm(dim=-1)
        active = mask_by_class(digit_caps, target_class)
        decoded = self.decoder_dense_act(self.decoder_dense(active))
        decoded = decoded.reshape(len(x), self.in_channels, self.input_size, self.input_size)
        reconstruction = self.decoder_conv(decoded)
        latent = self.latent_caps(flat).flatten(1)
        return (
            self.redshift(latent).squeeze(-1),
            probs,
            reconstruction,
            digit_caps.flatten(1),
            latent,
        )

    def capsule_features(
        self, x: torch.Tensor, target_class: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z, probs, reconstruction, _digit, latent = self.full_capsule_features(x, target_class)
        return z, probs, reconstruction, latent

    def forward(
        self, x: torch.Tensor, target_class: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, probs, reconstruction, _latent = self.capsule_features(x, target_class)
        return z, probs, reconstruction
