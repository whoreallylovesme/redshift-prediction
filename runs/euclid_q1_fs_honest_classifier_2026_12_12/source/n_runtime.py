from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from source.images import StrongImageStore

OLD = Path("/home/kadyrov/mash/astro/experiments/euclid_q1_clip_v2_2026_11")
PROCESSED = Path("/home/kadyrov/mash/astro/datasets/euclid_q1/processed_5m_v6")
STATE = OLD / "ft/P_final/P_final_20261025_state.pt"
STRONG = Path("/home/kadyrov/mash/astro/experiments/euclid_q1_strong_allfields_2026_11_22")


def runtime_code_root() -> Path:
    packaged = Path(__file__).resolve().parents[1] / "vendor/euclid_q1_clip_v2_2026_11/code"
    return packaged if packaged.is_dir() else OLD / "code"


def normalize_table(
    flux: np.ndarray, error: np.ndarray, valid: np.ndarray, normalizer: dict[str, object]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flux = np.asarray(flux, dtype=np.float64)
    error = np.asarray(error, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if (
        flux.ndim != 2
        or flux.shape != error.shape
        or flux.shape != valid.shape
        or flux.shape[1] != 14
    ):
        raise ValueError("raw14 flux, error and valid must have matching Nx14 shapes")
    valid = valid & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    scale = float(normalizer["physical_scale_ujy"])
    mean = np.asarray(normalizer["mean"], dtype=np.float64)
    std = np.asarray(normalizer["std"], dtype=np.float64)
    if scale <= 0 or mean.shape != (2,) or std.shape != (2,) or (std <= 0).any():
        raise ValueError("invalid table normalizer")
    values = np.zeros((*flux.shape, 2), dtype=np.float32)
    values[..., 0] = (np.arcsinh(np.where(valid, flux, 0.0) / scale) - mean[0]) / std[0]
    values[..., 1] = (np.log1p(np.where(valid, error, 0.0) / scale) - mean[1]) / std[1]
    values *= valid[..., None]
    return values, valid, valid.sum(axis=1) >= 2


class Raw14Store:
    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as saved:
            self.object_id = saved["object_id"].astype(np.int64)
            self.flux = saved["flux_ujy"]
            self.error = saved["fluxerr_ujy"]
            self.valid = saved["valid_measurement"]
            expected_bands = [
                "VIS", "Y", "J", "H", "U_EXT_MEGACAM", "G_EXT_HSC",
                "R_EXT_MEGACAM", "I_EXT_PANSTARRS", "Z_EXT_HSC", "U_EXT_DECAM",
                "G_EXT_DECAM", "R_EXT_DECAM", "I_EXT_DECAM", "Z_EXT_DECAM",
            ]
            if "bands" in saved.files and saved["bands"].tolist() != expected_bands:
                raise ValueError("raw14 band order differs from P_final")
            for values in (self.flux, self.error, self.valid):
                if values.shape != (len(self.object_id), 14):
                    raise ValueError("raw14 measurement shape mismatch")
        if len(np.unique(self.object_id)) != len(self.object_id):
            raise ValueError("duplicate raw14 object_id")
        self.lookup = {int(value): index for index, value in enumerate(self.object_id)}

    def batch(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        try:
            rows = np.array([self.lookup[int(value)] for value in ids], dtype=np.int64)
        except KeyError as error:
            raise KeyError("raw14 coverage failure") from error
        return self.flux[rows], self.error[rows], self.valid[rows]


class PfinalFeatureRuntime:
    def __init__(
        self,
        raw14_path: Path,
        *,
        image_index: Path,
        processed: Path = PROCESSED,
        state_path: Path = STATE,
        device: str = "cpu",
    ) -> None:
        sys.path.insert(0, str(runtime_code_root()))
        import fthead_v11 as fthead
        import v2common as common

        self.device = torch.device(device)
        model = fthead.BinNet(common.ITNetwork(), 0).to(self.device)
        model.load_state_dict(torch.load(state_path, map_location=self.device, weights_only=True))
        self.model = model.eval()
        self.raw14 = Raw14Store(raw14_path)
        self.normalizer = json.loads((processed / "metadata/normalizers.json").read_text())
        self.descriptor = torch.as_tensor(
            np.load(processed / "metadata/band_descriptors.npy"), device=self.device
        )
        self.store = StrongImageStore(image_index, self.normalizer["image"])

    def images(self, ids: np.ndarray) -> np.ndarray:
        return self.store.batch(ids)

    @torch.no_grad()
    def features(self, ids: np.ndarray) -> np.ndarray:
        flux, error, valid = self.raw14.batch(ids)
        values, mask, available = normalize_table(
            flux, error, valid, self.normalizer["table"]
        )
        images = self.images(ids)
        encoded = self.model.it.encode(
            image=torch.as_tensor(images, device=self.device, dtype=torch.float32),
            image_available=torch.ones(len(ids), dtype=torch.bool, device=self.device),
            table_values=torch.as_tensor(values, device=self.device, dtype=torch.float32),
            table_mask=torch.as_tensor(mask, device=self.device),
            table_available=torch.as_tensor(available, device=self.device),
            table_descriptor=self.descriptor,
        )
        features = torch.cat(
            [
                encoded.image.features,
                encoded.table.features,
                encoded.image.available[:, None].float(),
                encoded.table.available[:, None].float(),
            ],
            dim=1,
        )
        return features.float().cpu().numpy()
