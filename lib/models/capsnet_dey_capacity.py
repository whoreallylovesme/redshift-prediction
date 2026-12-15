from __future__ import annotations

from lib.models.capsnet_dey_variants import DeyReadoutCapsNet
from lib.models.nn.capsnet import CapsNet, CapsuleLayer, Conv2DCaps, ConvCapsuleLayer3D


def replace_capsule_capacity(
    model: CapsNet, spatial_caps: int, late_atoms: int, routings: int
) -> None:
    if spatial_caps <= 0 or late_atoms <= 0:
        raise ValueError("Capsule counts and atoms must be positive")
    c, a = spatial_caps, late_atoms
    model.b1_down = Conv2DCaps(128, 1, c, 4, kernel_size=3, stride=2)
    model.b1_skip = Conv2DCaps(c, 4, c, 4, kernel_size=3, stride=1)
    model.b1_a = Conv2DCaps(c, 4, c, 4, kernel_size=3, stride=1)
    model.b1_b = Conv2DCaps(c, 4, c, 4, kernel_size=3, stride=1)
    model.b2_down = Conv2DCaps(c, 4, c, a, kernel_size=3, stride=2)
    model.b2_skip = Conv2DCaps(c, a, c, a, kernel_size=3, stride=1)
    model.b2_a = Conv2DCaps(c, a, c, a, kernel_size=3, stride=1)
    model.b2_b = Conv2DCaps(c, a, c, a, kernel_size=3, stride=1)
    model.b3_down = Conv2DCaps(c, a, c, a, kernel_size=3, stride=2)
    model.b3_skip = Conv2DCaps(c, a, c, a, kernel_size=3, stride=1)
    model.b3_a = Conv2DCaps(c, a, c, a, kernel_size=3, stride=1)
    model.b3_b = Conv2DCaps(c, a, c, a, kernel_size=3, stride=1)
    model.b4_down = Conv2DCaps(c, a, c, a, kernel_size=3, stride=2)
    model.b4_skip = ConvCapsuleLayer3D(c, a, c, a, kernel_size=3, stride=1, routings=routings)
    model.b4_a = Conv2DCaps(c, a, c, a, kernel_size=3, stride=1)
    model.b4_b = Conv2DCaps(c, a, c, a, kernel_size=3, stride=1)
    model.digit_caps = CapsuleLayer(
        in_num_caps=c * 80,
        in_dim_caps=a,
        num_caps=2,
        dim_caps=model.dim_capsule,
        routings=routings,
    )


class DeyCapacityCapsNet(CapsNet):
    def __init__(
        self,
        spatial_caps: int = 32,
        late_atoms: int = 8,
        dim_capsule: int = 16,
        routings: int = 3,
    ) -> None:
        super().__init__(
            in_channels=4,
            input_size=64,
            num_class=2,
            dim_capsule=dim_capsule,
            routings=routings,
        )
        replace_capsule_capacity(self, spatial_caps, late_atoms, routings)


class DeyCapacityReadoutCapsNet(DeyReadoutCapsNet):
    def __init__(
        self,
        readout: str,
        spatial_caps: int = 32,
        late_atoms: int = 8,
        dim_capsule: int = 16,
        routings: int = 3,
    ) -> None:
        super().__init__(
            readout=readout,
            in_channels=4,
            input_size=64,
            dim_capsule=dim_capsule,
            routings=routings,
        )
        replace_capsule_capacity(self, spatial_caps, late_atoms, routings)
