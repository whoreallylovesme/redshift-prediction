from __future__ import annotations

import itertools

import numpy as np

BANDS = ("VIS", "Y", "J", "H")
RADII = (2.0, 4.0, 8.0, 16.0)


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
        error = np.sqrt(np.nansum(np.where(valid & aperture, raw_error**2, np.nan), axis=(-2, -1)))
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
