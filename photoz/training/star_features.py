from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

BANDS = ("VIS", "Y", "J", "H")
RADII = (2.0, 4.0, 8.0, 16.0)
FEATURE_KEYS = (
    "image",
    "image_available",
    "table_values",
    "table_mask",
    "table_available",
)


def image_features(
    images: np.ndarray, normalizer: dict[str, object]
) -> tuple[np.ndarray, list[str]]:
    images = np.asarray(images, dtype=np.float64)
    if images.ndim != 4 or images.shape[1:] != (12, 64, 64):
        raise ValueError("images must have shape Bx12x64x64")
    if not np.isfinite(images).all():
        raise ValueError("normalized images must be finite")
    scale = np.asarray(normalizer["scale_ujy"], dtype=np.float64)
    mean = np.asarray(normalizer["mean"], dtype=np.float64)
    std = np.asarray(normalizer["std"], dtype=np.float64)
    if scale.shape != (4,) or mean.shape != (8,) or std.shape != (8,):
        raise ValueError("invalid image normalizer")
    if (scale <= 0).any() or (std <= 0).any():
        raise ValueError("normalizer scales must be positive")
    valid = images[:, 8:12] > 0.5
    raw_flux = scale[None, :, None, None] * np.sinh(
        images[:, :4] * std[None, :4, None, None] + mean[None, :4, None, None]
    )
    raw_flux = np.where(valid, raw_flux, np.nan)
    raw_error = scale[None, :, None, None] * np.expm1(
        images[:, 4:8] * std[None, 4:, None, None] + mean[None, 4:, None, None]
    )
    raw_error = np.where(valid & (raw_error > 0), raw_error, np.nan)
    yy, xx = np.mgrid[:64, :64]
    radius = np.hypot(yy - 31.5, xx - 31.5)
    background_region = (radius >= 20) & (radius <= 28)
    background = np.full((len(images), 4), np.nan)
    for band in range(4):
        available = valid[:, band][:, background_region].any(axis=1)
        if available.any():
            background[available, band] = np.nanmedian(
                raw_flux[available, band][:, background_region], axis=1
            )
    flux_by_radius = {}
    columns = []
    names = []
    for value in RADII:
        aperture = radius <= value
        count = (valid & aperture).sum(axis=(-2, -1))
        flux = np.nansum(np.where(valid & aperture, raw_flux, np.nan), axis=(-2, -1))
        flux -= background * count
        error = np.sqrt(
            np.nansum(np.where(valid & aperture, raw_error**2, np.nan), axis=(-2, -1))
        )
        flux = np.where(count > 0, flux, np.nan)
        error = np.where(count > 0, error, np.nan)
        flux_by_radius[value] = flux
        coverage = count / int(aperture.sum())
        snr = np.divide(
            flux,
            error,
            out=np.full_like(flux, np.nan),
            where=np.isfinite(flux) & np.isfinite(error) & (error > 0),
        )
        for band, name in enumerate(BANDS):
            for suffix, data in (
                ("flux_asinh", np.arcsinh(flux[:, band] / scale[band])),
                ("snr_signed_log", np.sign(snr[:, band]) * np.log1p(np.abs(snr[:, band]))),
                ("coverage", coverage[:, band]),
            ):
                columns.append(data)
                names.append(f"{suffix}_{name}_r{value:g}")
    for value in RADII:
        transformed = np.arcsinh(flux_by_radius[value] / scale[None, :])
        for first, second in itertools.combinations(range(4), 2):
            columns.append(transformed[:, first] - transformed[:, second])
            names.append(f"color_{BANDS[first]}_{BANDS[second]}_r{value:g}")
    for inner, outer in ((2.0, 16.0), (4.0, 16.0)):
        denominator = flux_by_radius[outer]
        ratio = np.divide(
            flux_by_radius[inner],
            denominator,
            out=np.full_like(denominator, np.nan),
            where=np.isfinite(denominator) & (denominator > 0),
        )
        for band, name in enumerate(BANDS):
            columns.append(ratio[:, band])
            names.append(f"concentration_{name}_r{inner:g}_r{outer:g}")
    for band, name in enumerate(BANDS):
        columns.append(np.arcsinh(background[:, band] / scale[band]))
        names.append(f"background_asinh_{name}")
    features = np.column_stack(columns).astype(np.float64)
    features[np.isinf(features)] = np.nan
    return features, names


def _ids(values: NDArray[Any], *, name: str = "object_id") -> NDArray[np.int64]:
    result = np.asarray(values)
    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if result.dtype != np.int64:
        raise ValueError(f"{name} must have dtype int64")
    if len(np.unique(result)) != len(result):
        raise ValueError(f"Duplicate {name}")
    return result


def read_rows(dataset: h5py.Dataset, rows: NDArray[np.int64]) -> NDArray[Any]:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1 or len(np.unique(rows)) != len(rows):
        raise ValueError("H5 rows must be one-dimensional and unique")
    if (rows < 0).any() or (rows >= len(dataset)).any():
        raise IndexError("H5 row outside dataset")
    out: NDArray[Any] = np.empty((len(rows),) + tuple(dataset.shape[1:]), dataset.dtype)
    if not len(rows):
        return out
    order = np.argsort(rows, kind="stable")
    ordered = rows[order]
    breaks = np.flatnonzero(np.diff(ordered) != 1) + 1
    for start, end in zip(
        np.r_[0, breaks], np.r_[breaks, len(ordered)], strict=True
    ):
        out[order[start:end]] = dataset[int(ordered[start]) : int(ordered[end - 1]) + 1]
    return out


@dataclass(frozen=True)
class PacketSource:
    name: str
    path: Path
    object_id: NDArray[np.int64]

    @classmethod
    def load(cls, name: str, path: Path) -> PacketSource:
        with h5py.File(path, "r") as handle:
            object_id = _ids(handle["object_id"][:])
        return cls(name=name, path=path, object_id=object_id)

    def take(self, rows: NDArray[np.int64]) -> NDArray[np.int64]:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim != 1 or len(np.unique(rows)) != len(rows):
            raise ValueError("Packet indices must be one-dimensional and unique")
        if (rows < 0).any() or (rows >= len(self.object_id)).any():
            raise IndexError("Packet index outside object_id")
        return self.object_id[rows].copy()

    def locate(
        self, requested: NDArray[np.int64]
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        requested = _ids(requested, name="requested object_id")
        found_rows = np.flatnonzero(np.isin(self.object_id, requested))
        lookup = {int(self.object_id[row]): int(row) for row in found_rows}
        present = np.isin(requested, list(lookup), assume_unique=False)
        ids = requested[present]
        rows = np.asarray([lookup[int(value)] for value in ids], dtype=np.int64)
        return ids, rows


@dataclass(frozen=True)
class ExistingFeatures:
    pixel84: NDArray[np.float32]
    pfinal514: NDArray[np.float32]
    mask: NDArray[np.bool_]


def load_existing_bundles(
    paths: list[Path], union_ids: NDArray[np.int64]
) -> ExistingFeatures:
    union_ids = _ids(union_ids, name="union object_id")
    lookup = {int(value): index for index, value in enumerate(union_ids)}
    pixel = np.zeros((len(union_ids), 84), dtype=np.float32)
    pfinal = np.zeros((len(union_ids), 514), dtype=np.float32)
    covered = np.zeros(len(union_ids), dtype=np.bool_)
    seen: set[int] = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            if not {"object_id", "pixel84", "pfinal514"}.issubset(saved.files):
                raise ValueError("Feature bundle requires object_id, pixel84 and pfinal514")
            object_id = _ids(saved["object_id"])
            source_pixel = np.asarray(saved["pixel84"], dtype=np.float32)
            source_pfinal = np.asarray(saved["pfinal514"], dtype=np.float32)
        if source_pixel.shape != (len(object_id), 84) or source_pfinal.shape != (
            len(object_id),
            514,
        ):
            raise ValueError("Feature bundle shape mismatch")
        if np.isinf(source_pixel).any() or not np.isfinite(source_pfinal).all():
            raise ValueError("Invalid feature bundle values")
        duplicates = seen.intersection(int(value) for value in object_id)
        if duplicates:
            raise ValueError("Duplicate object_id across feature bundles")
        seen.update(int(value) for value in object_id)
        for row, value in enumerate(object_id):
            destination = lookup.get(int(value))
            if destination is not None:
                pixel[destination] = source_pixel[row]
                pfinal[destination] = source_pfinal[row]
                covered[destination] = True
    return ExistingFeatures(pixel84=pixel, pfinal514=pfinal, mask=covered)


class H5FeatureComputer:
    def __init__(
        self,
        *,
        model: Any,
        normalizer: dict[str, object],
        descriptor: NDArray[np.floating],
        device: Any,
        batch_size: int,
    ) -> None:
        import torch

        descriptor = np.asarray(descriptor, dtype=np.float32)
        if descriptor.shape != (14, 18) or not np.isfinite(descriptor).all():
            raise ValueError("table_descriptor must be a finite 14x18 array")
        self.model = model
        self.normalizer = normalizer
        self.descriptor = torch.as_tensor(descriptor, dtype=torch.float32, device=device)
        self.device = device
        self.batch_size = batch_size

    def compute(
        self, source: PacketSource, rows: NDArray[np.int64]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        import torch

        rows = np.asarray(rows, dtype=np.int64)
        pixel = np.empty((len(rows), 84), dtype=np.float32)
        pfinal = np.empty((len(rows), 514), dtype=np.float32)
        with h5py.File(source.path, "r") as handle:
            for begin in range(0, len(rows), self.batch_size):
                batch_rows = rows[begin : begin + self.batch_size]
                arrays = {key: read_rows(handle[key], batch_rows) for key in FEATURE_KEYS}
                batch_pixel, _ = image_features(arrays["image"], self.normalizer)
                with torch.no_grad():
                    encoded = self.model.it.encode(
                        image=torch.as_tensor(
                            arrays["image"], dtype=torch.float32, device=self.device
                        ),
                        image_available=torch.as_tensor(
                            arrays["image_available"], dtype=torch.bool, device=self.device
                        ),
                        table_values=torch.as_tensor(
                            arrays["table_values"], dtype=torch.float32, device=self.device
                        ),
                        table_mask=torch.as_tensor(
                            arrays["table_mask"], dtype=torch.bool, device=self.device
                        ),
                        table_available=torch.as_tensor(
                            arrays["table_available"], dtype=torch.bool, device=self.device
                        ),
                        table_descriptor=self.descriptor,
                    )
                    batch_pfinal = torch.cat(
                        (
                            encoded.image.features,
                            encoded.table.features,
                            encoded.image.available[:, None].float(),
                            encoded.table.available[:, None].float(),
                        ),
                        dim=1,
                    )
                end = begin + len(batch_rows)
                pixel[begin:end] = batch_pixel.astype(np.float32)
                pfinal[begin:end] = batch_pfinal.float().cpu().numpy().astype(np.float32)
        if pixel.shape != (len(rows), 84) or pfinal.shape != (len(rows), 514):
            raise ValueError("Computed feature shape mismatch")
        if np.isinf(pixel).any() or not np.isfinite(pfinal).all():
            raise ValueError("Invalid computed features")
        return pixel, pfinal


def _load_pfinal_model(path: Path, device: Any) -> Any:
    import torch

    from photoz.models.nn.euclid_clip import BinNet, ITNetwork

    model = BinNet(ITNetwork())
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def nan_mask_differences(first: NDArray[Any], second: NDArray[Any]) -> int:
    first = np.asarray(first)
    second = np.asarray(second)
    if first.shape != second.shape:
        raise ValueError("Parity feature shapes differ")
    return int(np.count_nonzero(np.isnan(first) != np.isnan(second)))


def max_abs_difference(first: NDArray[Any], second: NDArray[Any]) -> float:
    first = np.asarray(first)
    second = np.asarray(second)
    if first.shape != second.shape:
        raise ValueError("Parity feature shapes differ")
    observed = ~np.isnan(first) & ~np.isnan(second)
    if not observed.any():
        return 0.0
    difference = np.abs(first[observed].astype(np.float64) - second[observed].astype(np.float64))
    return float(difference.max(initial=0.0))
