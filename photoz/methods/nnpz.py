from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from lib.report.posterior_metadata import PosteriorMetadata
from lib.utils.artifacts import sha256_file
from lib.utils.utils import load_yaml_as
from photoz.data.identifiers import exact_ids

DR1_REDSHIFT_GRID = np.linspace(0.0, 6.0, 601, dtype=np.float64)


class NnpzConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    neighbors: int = Field(default=30, gt=0)
    amplitude_mu: float = 0.04
    amplitude_sigma: float = Field(default=0.2, gt=0)
    amplitude_max_offset_mag: float = Field(default=1.5, gt=0)
    prior_floor: float = Field(default=1e-10, gt=0)
    neighbor_weight_floor: float = Field(default=1e-3, gt=0)
    smoothing_sigma: float = Field(default=0.02, ge=0)
    systematic_flux_fraction: float = Field(default=0.02, ge=0)
    systematic_as_variance: bool = True


def target_variance(
    flux: NDArray[np.floating], error: NDArray[np.floating], cfg: NnpzConfig
) -> NDArray[np.float64]:
    flux64 = np.asarray(flux, dtype=np.float64)
    error64 = np.asarray(error, dtype=np.float64)
    if cfg.systematic_as_variance:
        systematic = cfg.systematic_flux_fraction * np.abs(flux64)
    else:
        systematic = (cfg.systematic_flux_fraction * flux64) ** 2
    result: NDArray[np.float64] = np.where(error64 >= 0, error64**2 + systematic, np.nan)
    return result


@dataclass(frozen=True)
class NeighborSelection:
    indices: NDArray[np.int64]
    log_weights: NDArray[np.float64]
    scales: NDArray[np.float64]
    flags: NDArray[np.int16]
    effective_neighbors: NDArray[np.float64]


def amplitude_bounds(cfg: NnpzConfig) -> tuple[float, float]:
    centre = cfg.amplitude_mu - cfg.amplitude_sigma**2
    peak = -centre - np.log(cfg.amplitude_sigma * np.sqrt(2 * np.pi))
    peak -= (cfg.amplitude_sigma**2) / 2
    halfwidth = cfg.amplitude_sigma * np.sqrt(2 * max(0.0, peak - np.log(cfg.prior_floor)))
    lo = max(centre - halfwidth, -cfg.amplitude_max_offset_mag * np.log(10) / 2.5)
    hi = min(centre + halfwidth, cfg.amplitude_max_offset_mag * np.log(10) / 2.5)
    if not lo < hi:
        raise ValueError("Amplitude prior has no admissible range")
    return float(lo), float(hi)


def _prior_terms(
    x: NDArray[np.float64], cfg: NnpzConfig
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    sigma = cfg.amplitude_sigma
    constant = np.log(sigma * np.sqrt(2 * np.pi))
    penalty = (x - cfg.amplitude_mu) ** 2 / (2 * sigma**2) + x + constant
    first = (x - cfg.amplitude_mu) / sigma**2 + 1
    second = np.full_like(x, 1 / sigma**2)
    return penalty, first, second


def _objective(
    x: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
    cfg: NnpzConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    amplitude = np.exp(x)
    penalty, prior_first, prior_second = _prior_terms(x, cfg)
    value = 0.5 * (amplitude**2 * a - 2 * amplitude * b + c) + penalty
    first = amplitude**2 * a - amplitude * b + prior_first
    second = 2 * amplitude**2 * a - amplitude * b + prior_second
    return value, first, second


def optimize_amplitudes(
    a: NDArray[np.float64], b: NDArray[np.float64], c: NDArray[np.float64], cfg: NnpzConfig
) -> NDArray[np.float64]:
    if len(a) == 0:
        return np.array([], dtype=np.float64)
    lo, hi = amplitude_bounds(cfg)
    x = np.full_like(a, lo)
    best_value = np.full_like(a, np.inf)
    for candidate in np.linspace(lo, hi, 17):
        start = np.full_like(a, candidate)
        value, _, _ = _objective(start, a, b, c, cfg)
        choose = value < best_value
        x[choose] = candidate
        best_value[choose] = value[choose]
    for _ in range(50):
        value, first, second = _objective(x, a, b, c, cfg)
        direction = np.where(second > 1e-12, -first / np.where(second > 0, second, 1.0), 0.0)
        fallback = np.where(first > 0, -0.5, 0.5)
        step = np.where(second > 1e-12, direction, fallback)
        step = np.clip(step, -0.75, 0.75)
        candidate = np.clip(x + step, lo, hi)
        for _ in range(16):
            trial = np.clip(candidate, lo, hi)
            trial_value, _, _ = _objective(trial, a, b, c, cfg)
            worse = trial_value > value
            if not np.any(worse):
                break
            candidate[worse] = (candidate[worse] + x[worse]) / 2
        improved = trial_value <= value
        change = np.where(improved, np.abs(trial - x), 0.0)
        x = np.where(improved, trial, x)
        if float(np.max(change, initial=0.0)) < 1e-11:
            break
    best = x.copy()
    best_value, _, _ = _objective(best, a, b, c, cfg)
    for endpoint in (np.full_like(x, lo), np.full_like(x, hi)):
        value, _, _ = _objective(endpoint, a, b, c, cfg)
        choose = value < best_value
        best[choose] = endpoint[choose]
        best_value[choose] = value[choose]
    result: NDArray[np.float64] = np.exp(best)
    return result


def match_target(
    reference_flux: NDArray[np.floating],
    target_flux: NDArray[np.floating],
    target_var: NDArray[np.floating],
    reference_weight: NDArray[np.floating],
    cfg: NnpzConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    reference = np.asarray(reference_flux, dtype=np.float64)
    target = np.asarray(target_flux, dtype=np.float64)
    variance = np.asarray(target_var, dtype=np.float64)
    ref_weight = np.asarray(reference_weight, dtype=np.float64)
    if reference.ndim != 2 or target.ndim != 1 or variance.ndim != 1:
        raise ValueError("Expected reference [N,B], target [B] and variance [B]")
    if reference.shape[1] != len(target) or variance.shape != target.shape:
        raise ValueError("Photometric band dimensions differ")
    if ref_weight.shape != (len(reference),):
        raise ValueError("Reference weight dimensions differ")
    valid = (
        np.isfinite(reference)
        & np.isfinite(target)[None, :]
        & np.isfinite(variance)[None, :]
        & (variance > 0)[None, :]
    )
    inverse_variance = np.where(valid, 1 / variance[None, :], 0.0)
    masked_reference = np.where(valid, reference, 0.0)
    a = np.sum(masked_reference**2 * inverse_variance, axis=1)
    b = np.sum(masked_reference * target[None, :] * inverse_variance, axis=1)
    masked_target = np.where(valid, target[None, :], 0.0)
    c = np.sum(masked_target**2 * inverse_variance, axis=1)
    scales = np.ones(len(reference), dtype=np.float64)
    usable = np.any(valid, axis=1) & (a > 0) & np.isfinite(a) & np.isfinite(b)
    scales[usable] = optimize_amplitudes(a[usable], b[usable], c[usable], cfg)
    chi2 = scales**2 * a - 2 * scales * b + c
    x = np.log(scales)
    log_prior = -(x - cfg.amplitude_mu) ** 2 / (2 * cfg.amplitude_sigma**2)
    log_prior -= x + np.log(cfg.amplitude_sigma * np.sqrt(2 * np.pi))
    log_reference_weight = np.full(len(ref_weight), -np.inf)
    np.log(ref_weight, out=log_reference_weight, where=ref_weight > 0)
    log_weight = -0.5 * chi2 + log_prior + log_reference_weight
    log_weight[~usable | ~np.isfinite(log_weight)] = -np.inf
    return log_weight, scales


def select_neighbors(
    log_weight: NDArray[np.floating], scales: NDArray[np.floating], cfg: NnpzConfig
) -> NeighborSelection:
    log_weights = np.atleast_2d(np.asarray(log_weight, dtype=np.float64))
    scale_values = np.atleast_2d(np.asarray(scales, dtype=np.float64))
    if log_weights.shape != scale_values.shape:
        raise ValueError("Weight and scale dimensions differ")
    if np.isnan(log_weights).any():
        raise ValueError("NaN neighbor weights are not supported")
    count = min(cfg.neighbors, log_weights.shape[1])
    order = np.argsort(-log_weights, axis=1, kind="stable")[:, :count]
    selected = np.take_along_axis(log_weights, order, axis=1)
    selected_scales = np.take_along_axis(scale_values, order, axis=1)
    flags = (np.max(selected, axis=1) <= np.log(cfg.neighbor_weight_floor)).astype(np.int16)
    effective = np.zeros(len(selected), dtype=np.float64)
    for i, row in enumerate(selected):
        finite = np.isfinite(row)
        if np.any(finite):
            weights = np.exp(row[finite] - np.max(row[finite]))
            effective[i] = weights.sum() ** 2 / np.sum(weights**2)
    return NeighborSelection(
        indices=order.astype(np.int64),
        log_weights=selected,
        scales=selected_scales,
        flags=flags,
        effective_neighbors=effective,
    )


def _normalize_pdf(grid: NDArray[np.float64], pdf: NDArray[np.float64]) -> NDArray[np.float64]:
    mass = np.asarray(np.trapezoid(pdf, grid, axis=1), dtype=np.float64)
    good = np.isfinite(mass) & (mass > 0)
    result = np.zeros_like(pdf)
    result[good] = pdf[good] / mass[good, None]
    return result


def coadd_posteriors(
    reference_pdf: NDArray[np.floating],
    grid: NDArray[np.floating],
    selection: NeighborSelection,
    cfg: NnpzConfig,
) -> NDArray[np.float64]:
    reference = np.asarray(reference_pdf, dtype=np.float64)
    axis = np.asarray(grid, dtype=np.float64)
    if reference.ndim != 2 or reference.shape[1] != len(axis):
        raise ValueError("Reference PDF and redshift grid dimensions differ")
    output = np.zeros((len(selection.indices), len(axis)), dtype=np.float64)
    for i, (indices, log_weights) in enumerate(
        zip(selection.indices, selection.log_weights, strict=True)
    ):
        finite = np.isfinite(log_weights)
        if not np.any(finite):
            continue
        weights = np.exp(log_weights[finite] - np.max(log_weights[finite]))
        weights /= weights.sum()
        output[i] = np.sum(reference[indices[finite]] * weights[:, None], axis=0)
    output = _normalize_pdf(axis, np.maximum(output, 0.0))
    if cfg.smoothing_sigma > 0:
        step = np.diff(axis)
        if not np.allclose(step, step[0], rtol=5e-5, atol=1e-8):
            raise ValueError("Gaussian PDF smoothing requires a uniform redshift grid")
        from scipy.stats import norm

        kernel = norm.pdf(axis, loc=axis[len(axis) // 2], scale=cfg.smoothing_sigma)
        kernel /= kernel.sum()
        for i, row in enumerate(output):
            if np.any(row):
                output[i] = np.convolve(row, kernel, mode="same")
    return output


def _cdf(grid: NDArray[np.float64], pdf: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.zeros_like(pdf)
    result[:, 1:] = np.cumsum((pdf[:, 1:] + pdf[:, :-1]) / 2 * np.diff(grid), axis=1)
    return result


def posterior_summary(
    grid: NDArray[np.floating], pdf: NDArray[np.floating]
) -> dict[str, NDArray[np.float64]]:
    axis = np.asarray(grid, dtype=np.float64)
    values = np.atleast_2d(np.asarray(pdf, dtype=np.float64))
    if values.ndim != 2 or values.shape[1] != len(axis):
        raise ValueError("PDF and redshift grid dimensions differ")
    cdf = _cdf(axis, values)
    total = cdf[:, -1]
    result: dict[str, NDArray[np.float64]] = {
        "phz_median": np.full(len(values), np.nan),
        "pdf_mode": np.full(len(values), np.nan),
    }
    for coverage in (70, 90, 95):
        result[f"phz_{coverage}_int_1"] = np.full(len(values), np.nan)
        result[f"phz_{coverage}_int_2"] = np.full(len(values), np.nan)
    for i, row_cdf in enumerate(cdf):
        if not np.isfinite(total[i]) or total[i] <= 0:
            continue
        normalized = row_cdf / total[i]
        result["phz_median"][i] = np.interp(0.5, normalized, axis)
        result["pdf_mode"][i] = axis[np.argmax(values[i])]
        for coverage in (70, 90, 95):
            probability = coverage / 100
            lo = np.full(len(axis), np.nan)
            hi = np.full(len(axis), np.nan)
            for left in range(len(axis) - 1):
                wanted = normalized[left] + probability
                if wanted > 1:
                    break
                right = int(np.searchsorted(normalized, wanted))
                if right <= left or right >= len(axis):
                    continue
                fraction = (wanted - normalized[right - 1]) / (
                    normalized[right] - normalized[right - 1]
                )
                hi[left] = axis[right - 1] + fraction * (axis[right] - axis[right - 1])
                lo[left] = axis[left]
            widths = hi - lo
            if np.any(np.isfinite(widths)):
                best = int(np.nanargmin(widths))
                result[f"phz_{coverage}_int_1"][i] = lo[best]
                result[f"phz_{coverage}_int_2"][i] = hi[best]
    return result


class ReferenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: Path
    photometry: Path
    index: Path
    pdz_pattern: str = "pdz_data_{}.npy"
    bands: list[str] = Field(min_length=1)


class TargetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    catalog: Path
    id_column: str = "object_id"
    flux_columns: dict[str, str]
    error_columns: dict[str, str]
    extra_columns: list[str] = Field(default_factory=list)
    missing_values: list[float] = Field(default_factory=lambda: [-99.0])
    flux_unit: str = "uJy"
    ebv_column: str | None = None
    hdu: str | int = 1


class NnpzRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference: ReferenceConfig
    algorithm: NnpzConfig = Field(default_factory=NnpzConfig)
    sets: dict[str, TargetConfig]
    target_chunk_size: int = Field(default=16, gt=0)


@dataclass(frozen=True)
class ReferenceSample:
    ids: NDArray[np.int64]
    flux: NDArray[np.float64]
    ebv_correction: NDArray[np.float64] | None
    weight: NDArray[np.float64]
    pdf: NDArray[np.float64]
    grid: NDArray[np.float64]
    resources: tuple[Path, ...]


@dataclass(frozen=True)
class TargetSample:
    ids: NDArray[np.int64]
    flux: NDArray[np.float64]
    error: NDArray[np.float64]
    ebv: NDArray[np.float64] | None
    extra: pd.DataFrame


def _reference_path(cfg: ReferenceConfig, value: Path) -> Path:
    return value if value.is_absolute() else cfg.directory / value


def load_reference(cfg: ReferenceConfig) -> ReferenceSample:
    if len(set(cfg.bands)) != len(cfg.bands):
        raise ValueError("Reference bands must be unique")
    index_path = _reference_path(cfg, cfg.index)
    photometry_path = _reference_path(cfg, cfg.photometry)
    index = np.load(index_path, allow_pickle=False, mmap_mode="r")
    required = {"id", "pdz_file", "pdz_offset"}
    if index.dtype.names is None or not required.issubset(index.dtype.names):
        raise ValueError("NNPZ index requires id, pdz_file and pdz_offset")
    ids = np.asarray(index["id"], dtype=np.int64)
    if len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError("NNPZ index IDs must be nonempty and unique")
    with fits.open(photometry_path, memmap=False) as hdus:
        if "NNPZ_PHOTOMETRY" not in hdus:
            raise ValueError("Missing NNPZ_PHOTOMETRY HDU")
        table = hdus["NNPZ_PHOTOMETRY"]
        if table.header.get("PHOTYPE") != "F_nu_uJy":
            raise ValueError("NNPZ reference photometry must use F_nu_uJy")
        photometry_ids = np.asarray(table.data["ID"], dtype=np.int64)
        if len(np.unique(photometry_ids)) != len(photometry_ids):
            raise ValueError("NNPZ photometry IDs must be unique")
        rows = pd.Index(photometry_ids).get_indexer(ids)
        if np.any(rows < 0):
            raise ValueError("Reference index and photometry IDs differ")
        flux = np.column_stack(
            [np.asarray(table.data[band], dtype=np.float64)[rows] for band in cfg.bands]
        )
        correction_columns = [f"{band}_EBV_CORR" for band in cfg.bands]
        present = [name in table.columns.names for name in correction_columns]
        if any(present) and not all(present):
            raise ValueError("EBV correction must be present for every reference band")
        ebv_correction = (
            np.column_stack(
                [
                    np.asarray(table.data[name], dtype=np.float64)[rows]
                    for name in correction_columns
                ]
            )
            if all(present)
            else None
        )
    weight = (
        np.asarray(index["weight"], dtype=np.float64)
        if "weight" in index.dtype.names
        else np.ones(len(ids), dtype=np.float64)
    )
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("Reference weights must be finite and nonnegative")
    file_ids = np.asarray(index["pdz_file"], dtype=np.int64)
    offsets = np.asarray(index["pdz_offset"], dtype=np.int64)
    if (file_ids <= 0).any() or (offsets <= 0).any():
        raise ValueError("Every reference object requires a PDZ location")
    pdf: NDArray[np.float64] | None = None
    grid: NDArray[np.float64] | None = None
    resources = [index_path, photometry_path]
    for file_id in sorted(set(file_ids.tolist())):
        path = _reference_path(cfg, Path(cfg.pdz_pattern.format(file_id)))
        data = np.load(path, allow_pickle=False, mmap_mode="r")
        if data.ndim != 2 or data.shape[0] < 2:
            raise ValueError(f"Invalid PDZ array in {path}")
        current_grid = np.asarray(data[0], dtype=np.float64)
        if not np.isfinite(current_grid).all() or not (np.diff(current_grid) > 0).all():
            raise ValueError("PDZ redshift grid must be finite and strictly increasing")
        if grid is None:
            grid = current_grid
            pdf = np.zeros((len(ids), len(grid)), dtype=np.float64)
        if grid.shape != current_grid.shape or not np.array_equal(grid, current_grid):
            raise ValueError("PDZ redshift grids differ between files")
        rows_for_file = np.flatnonzero(file_ids == file_id)
        file_offsets = offsets[rows_for_file]
        if len(np.unique(file_offsets)) != len(file_offsets):
            raise ValueError("Duplicate PDZ locations in the reference index")
        if (file_offsets >= data.shape[0]).any():
            raise ValueError("PDZ offset exceeds the data array")
        if data.shape[1] != len(grid):
            raise ValueError("PDZ values and redshift grid dimensions differ")
        assert pdf is not None
        pdf[rows_for_file] = np.asarray(data[file_offsets], dtype=np.float64)
        resources.append(path)
    if pdf is None or grid is None or not np.isfinite(pdf).all():
        raise ValueError("Reference sample contains no valid PDZ")
    return ReferenceSample(
        ids=ids,
        flux=flux,
        ebv_correction=ebv_correction,
        weight=weight,
        pdf=pdf,
        grid=grid,
        resources=tuple(resources),
    )


def redden_reference(
    reference_flux: NDArray[np.floating],
    correction: NDArray[np.floating],
    ebv: float,
) -> NDArray[np.float64]:
    flux = np.asarray(reference_flux, dtype=np.float64)
    coefficients = np.asarray(correction, dtype=np.float64)
    if flux.shape != coefficients.shape:
        raise ValueError("Reference flux and EBV correction dimensions differ")
    if not np.isfinite(ebv):
        raise ValueError("Target E(B-V) must be finite")
    result: NDArray[np.float64] = flux * 10 ** (-0.4 * coefficients * ebv)
    return result


def _native_column(values: NDArray[Any]) -> NDArray[Any]:
    array = np.asarray(values)
    if array.dtype.byteorder == ">":
        return array.byteswap().view(array.dtype.newbyteorder("="))
    return array


def _target_frame(cfg: TargetConfig) -> pd.DataFrame:
    columns = [
        cfg.id_column,
        *cfg.flux_columns.values(),
        *cfg.error_columns.values(),
        *cfg.extra_columns,
        *([cfg.ebv_column] if cfg.ebv_column else []),
    ]
    if cfg.catalog.suffix.lower() == ".parquet":
        frame = pd.read_parquet(cfg.catalog, columns=list(dict.fromkeys(columns)))
    else:
        with fits.open(cfg.catalog, memmap=False) as hdus:
            table = hdus[cfg.hdu]
            if cfg.flux_unit != "uJy":
                raise ValueError(f"Target flux_unit must be uJy, got {cfg.flux_unit}")
            for name in [*cfg.flux_columns.values(), *cfg.error_columns.values()]:
                unit = table.columns[name].unit
                if unit is not None and unit != cfg.flux_unit:
                    raise ValueError(f"Target column {name} must use uJy, got {unit}")
            frame = pd.DataFrame(
                {name: _native_column(table.data[name]) for name in dict.fromkeys(columns)}
            )
    exact_ids(frame, (cfg.id_column,))
    if frame[cfg.id_column].duplicated().any():
        raise ValueError("Target object IDs must be unique")
    return frame


def load_target(cfg: TargetConfig, bands: list[str]) -> TargetSample:
    if set(cfg.flux_columns) != set(bands) or set(cfg.error_columns) != set(bands):
        raise ValueError("Target flux/error columns must match the reference bands")
    frame = _target_frame(cfg)
    ids = frame[cfg.id_column].to_numpy(np.int64)
    flux = np.column_stack(
        [frame[cfg.flux_columns[band]].to_numpy(np.float64) for band in bands]
    )
    error = np.column_stack(
        [frame[cfg.error_columns[band]].to_numpy(np.float64) for band in bands]
    )
    for missing_value in cfg.missing_values:
        missing = (flux == missing_value) | (error == missing_value)
        flux[missing] = np.nan
        error[missing] = np.nan
    ebv = frame[cfg.ebv_column].to_numpy(np.float64) if cfg.ebv_column else None
    return TargetSample(ids, flux, error, ebv, frame[cfg.extra_columns].copy())


def _closest_neighbor_mean(
    reference: ReferenceSample, selection: NeighborSelection
) -> NDArray[np.float64]:
    result = np.full(len(selection.indices), np.nan)
    for i, index in enumerate(selection.indices[:, 0]):
        pdf = reference.pdf[index]
        mass = np.trapezoid(pdf, reference.grid)
        if np.isfinite(mass) and mass > 0:
            result[i] = np.trapezoid(pdf * reference.grid, reference.grid) / mass
    return result


def _predict_frame(
    reference: ReferenceSample, target: TargetSample, cfg: NnpzRecipe, set_name: str, config_id: str
) -> pd.DataFrame:
    algorithm = cfg.algorithm
    if target.ebv is not None and reference.ebv_correction is None:
        raise ValueError("Target E(B-V) requires reference EBV correction coefficients")
    frames = []
    for start in range(0, len(target.ids), cfg.target_chunk_size):
        stop = min(start + cfg.target_chunk_size, len(target.ids))
        variance = target_variance(target.flux[start:stop], target.error[start:stop], algorithm)
        matches = []
        for offset, (flux, var) in enumerate(
            zip(target.flux[start:stop], variance, strict=True)
        ):
            reference_flux = reference.flux
            if target.ebv is not None and reference.ebv_correction is not None:
                reference_flux = redden_reference(
                    reference.flux, reference.ebv_correction, float(target.ebv[start + offset])
                )
            matches.append(match_target(reference_flux, flux, var, reference.weight, algorithm))
        if not matches:
            continue
        log_weight, scales = (np.stack(values) for values in zip(*matches, strict=True))
        selection = select_neighbors(log_weight, scales, algorithm)
        pdf = coadd_posteriors(reference.pdf, reference.grid, selection, algorithm)
        summary = posterior_summary(reference.grid, pdf)
        neighbor_ids = reference.ids[selection.indices]
        frame = pd.DataFrame(
            {
                "object_id": target.ids[start:stop],
                "target_set": set_name,
                "config_id": config_id,
                "phz_flags": selection.flags,
                "effective_neighbors": selection.effective_neighbors,
                "closest_neighbor_mean": _closest_neighbor_mean(reference, selection),
                "neighbor_id": list(neighbor_ids),
                "neighbor_log_weight": list(selection.log_weights),
                "neighbor_scale": list(selection.scales),
                **summary,
            }
        )
        extra = target.extra.iloc[start:stop].reset_index(drop=True)
        if set(extra.columns).intersection(frame.columns):
            raise ValueError("Extra target columns collide with NNPZ outputs")
        frame = pd.concat([frame, extra], axis=1)
        frame["y_pred"] = frame["phz_median"]
        frame["has_prediction"] = np.isfinite(frame["y_pred"])
        frame["posterior_mass"] = [
            row if valid else None for row, valid in zip(pdf, frame.has_prediction, strict=True)
        ]
        frames.append(frame)
    if not frames:
        raise ValueError("Target catalogue is empty")
    return pd.concat(frames, ignore_index=True)


def predict(
    config_path: Path, set_name: str, out_dir: Path, *, include_posterior: bool = False
) -> Path:
    started = time.monotonic()
    cfg = load_yaml_as(config_path, NnpzRecipe)
    if set_name not in cfg.sets:
        raise ValueError(f"unknown set {set_name}")
    if out_dir.exists():
        raise FileExistsError(out_dir)
    reference = load_reference(cfg.reference)
    target_cfg = cfg.sets[set_name]
    target = load_target(target_cfg, cfg.reference.bands)
    config_id = sha256_file(config_path)[:8]
    frame = _predict_frame(reference, target, cfg, set_name, config_id)
    if not include_posterior:
        frame = frame.drop(columns="posterior_mass")
    out_dir.mkdir(parents=True, exist_ok=False)
    output = out_dir / "predictions.parquet"
    metadata = (
        PosteriorMetadata(posterior_column="posterior_mass", posterior_grid=reference.grid.tolist())
        if include_posterior
        else None
    )
    from photoz.methods.phosphoros import write_predictions

    write_predictions(frame, output, metadata)
    resources = {
        "recipe": config_path,
        "target": target_cfg.catalog,
        **{f"reference_{i}": path for i, path in enumerate(reference.resources)},
    }
    provenance: dict[str, Any] = {
        "method": "NNPZ",
        "implementation": "independent DR1 paper-compatible reproduction",
        "set": set_name,
        "seconds": time.monotonic() - started,
        "reference_rows": len(reference.ids),
        "target_rows": len(target.ids),
        "target_flux_unit": target_cfg.flux_unit,
        "algorithm": cfg.algorithm.model_dump(mode="json"),
        "resource_sha256": {name: sha256_file(path) for name, path in resources.items()},
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return output
