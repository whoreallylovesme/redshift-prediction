from __future__ import annotations

import torch
from torch import nn

from lib.models.nn.capsnet import CapsNet, mask_by_class


def flatten_caps(value: torch.Tensor) -> torch.Tensor:
    batch, capsules, atoms, height, width = value.shape
    return value.permute(0, 3, 4, 1, 2).reshape(batch, height * width * capsules, atoms)


def redshift_head(input_dim: int, dropout: float = 0.0) -> nn.Sequential:
    if not 0 <= dropout < 1:
        raise ValueError("Redshift dropout must be in [0,1)")
    layers: list[nn.Module] = []
    previous = input_dim
    for width in (128, 64, 32, 16):
        linear = nn.Linear(previous, width)
        nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
        nn.init.zeros_(linear.bias)
        layers.extend((linear, nn.PReLU()))
        if dropout:
            layers.append(nn.Dropout(dropout))
        previous = width
    output = nn.Linear(previous, 1)
    nn.init.kaiming_normal_(output.weight, nonlinearity="relu")
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


class DeyReadoutCapsNet(CapsNet):
    def __init__(
        self,
        readout: str,
        in_channels: int = 4,
        input_size: int = 64,
        dim_capsule: int = 16,
        routings: int = 3,
    ) -> None:
        if readout not in {"both", "soft"}:
            raise ValueError(f"Unknown Dey readout {readout}")
        super().__init__(
            in_channels=in_channels,
            input_size=input_size,
            num_class=2,
            dim_capsule=dim_capsule,
            routings=routings,
        )
        self.readout = readout
        if readout == "both":
            self.redshift = redshift_head(2 * dim_capsule)

    def forward(
        self, x: torch.Tensor, target_class: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        digit_caps = self.digit_caps(torch.cat((flatten_caps(u), flatten_caps(l1)), dim=1))
        probs = digit_caps.norm(dim=-1)
        active = mask_by_class(digit_caps, target_class)
        decoded = self.decoder_dense_act(self.decoder_dense(active))
        decoded = decoded.reshape(len(x), self.in_channels, self.input_size, self.input_size)
        reconstruction = self.decoder_conv(decoded)
        if self.readout == "both":
            features = digit_caps.flatten(1)
        else:
            weights = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
            features = (digit_caps * weights.unsqueeze(-1)).sum(dim=1)
        return self.redshift(features).squeeze(-1), probs, reconstruction


def build_dey_variant(
    readout: str = "active",
    dim_capsule: int = 16,
    routings: int = 3,
    in_channels: int = 4,
) -> CapsNet:
    if readout == "active":
        return CapsNet(
            in_channels=in_channels,
            input_size=64,
            num_class=2,
            dim_capsule=dim_capsule,
            routings=routings,
        )
    return DeyReadoutCapsNet(
        readout=readout,
        in_channels=in_channels,
        input_size=64,
        dim_capsule=dim_capsule,
        routings=routings,
    )
