from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from astropy.io import fits

from lib.config.snapshot import record_config
from lib.utils.artifacts import sha256_file
from photoz.methods.phosphoros import posterior

BANDS = ("u", "g", "r", "i", "z")
FILTERS = {band: f"SLOAN/SDSS.{band}" for band in BANDS}
CATALOG_TYPE = "TeddyHappySDSS"
GRID_NAME = "sdss_cosmos31.dat"
AUX_SHA256 = "825d4bc8ddafe65815d96c782606e2b258a0cfe928dae1c1cba285cfca1043c1"
DEFAULT_Z_AXIS = tuple(index / 100 for index in range(601))
EARLY_SEDS = tuple(f"Ell{index}_A_0" for index in range(1, 8)) + ("S0_A_0",)
YOUNG_SEDS = (
    "Sa_A_0",
    "Sa_A_1",
    "Sb_A_0",
    "Sb_A_1",
    "Sc_A_0",
    "Sc_A_1",
    "Sc_A_2",
    "Sd_A_0",
    "Sd_A_1",
    "Sd_A_2",
    "Sdm_A_0",
) + tuple(f"SB{index}_A_0" for index in range(12))
DUST_LAWS = ("SMC_Prevot", "SB_Calzetti", "SB_Calzetti_mod")
AB_ZERO_UJY = {"u": 3767.04e6, "g": 3631e6, "r": 3631e6, "i": 3631e6, "z": 3564.51e6}
SOFTENING = {"u": 1.4e-10, "g": 0.9e-10, "r": 1.2e-10, "i": 1.8e-10, "z": 7.4e-10}
DEFAULT_PRIOR_FILE = Path(__file__).with_name("Mr_flat_minus24_to0.dat")
PRIOR_SHA256 = "19cf98081679cd4f4360b597e94b16b5bc03d66677b20deb2ddf7ca169ffe6ab"
PHOSPHOROS_PRIORS = {"volume": 0.3, "luminosity": 1.0, "nz": False}
PREDICTION_COLUMNS = [
    "object_id",
    "catalog_row",
    "split",
    "z_spec",
    "z_pred",
    "pdf_status",
    "ppub_lo68",
    "ppub_hi68",
    "ppub_mode",
    "ppub_bestfit_z",
    "engine_missing_photometry_flag",
]


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def template_path(data_root: Path, dataset: str, split: str) -> Path:
    if dataset not in ("teddy", "happy") or split not in ("B", "C", "D"):
        raise ValueError("Expected teddy/happy and a frozen B/C/D split")
    suffix = ".cat" if dataset == "teddy" else ""
    return data_root / dataset.capitalize() / "forTemplateBased" / f"{dataset}T_{split}{suffix}"


def read_template_catalog(path: Path) -> pd.DataFrame:
    columns = [
        "object_id",
        *BANDS,
        *(f"{band}Err" for band in BANDS),
        "z_spec",
        "redshiftErr",
    ]
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=columns,
        dtype={"object_id": "string"},
    )
    if frame.empty or not frame.object_id.str.fullmatch(r"[0-9]+").all():
        raise ValueError(f"Empty catalogue or invalid SDSS ObjID: {path}")
    frame["object_id"] = pd.to_numeric(frame.object_id, errors="raise").astype(np.int64)
    z_spec = frame.z_spec.to_numpy(dtype=np.float64)
    if not np.isfinite(z_spec).all() or (z_spec <= -1).any():
        raise ValueError(f"Invalid reference redshift in {path}")
    frame["catalog_row"] = np.arange(len(frame), dtype=np.int64)
    frame = frame.drop_duplicates("object_id", keep="last").reset_index(drop=True)
    return frame


def sdss_asinh_to_flux(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    a = np.log(10.0) / 2.5
    for band in BANDS:
        magnitude = frame[band].to_numpy(dtype=np.float64)
        error = frame[f"{band}Err"].to_numpy(dtype=np.float64)
        b, f0 = SOFTENING[band], AB_ZERO_UJY[band]
        flux = 2 * b * f0 * np.sinh(-a * magnitude - np.log(b))
        flux_error = a * error * np.sqrt(flux**2 + (2 * b * f0) ** 2)
        valid = (
            np.isfinite(magnitude)
            & np.isfinite(error)
            & (error > 0)
            & np.isfinite(flux)
            & np.isfinite(flux_error)
            & (flux_error > 0)
        )
        output[f"flux_{band}"] = np.where(valid, flux, np.nan)
        output[f"fluxerr_{band}"] = np.where(valid, flux_error, np.nan)
    return output


def write_core_inputs(frame: pd.DataFrame, path: Path, split: str) -> pd.DataFrame:
    valid = np.column_stack(
        [
            np.isfinite(frame[f"flux_{band}"]) & np.isfinite(frame[f"fluxerr_{band}"])
            for band in BANDS
        ]
    )
    ledger = frame[["object_id", "catalog_row", "z_spec"]].copy()
    ledger["split"] = split
    ledger["n_valid_bands"] = valid.sum(axis=1).astype(np.int16)
    ledger["eligible"] = ledger.n_valid_bands >= 2
    eligible = frame.loc[ledger.eligible].copy()
    columns = [
        fits.Column(name="OBJECT_ID", format="K", array=eligible.object_id.to_numpy(dtype=np.int64))
    ]
    for band in BANDS:
        for prefix in ("flux", "fluxerr"):
            columns.append(
                fits.Column(
                    name=f"{prefix.upper()}_{band.upper()}",
                    format="D",
                    unit="uJy",
                    array=eligible[f"{prefix}_{band}"].to_numpy(dtype=np.float64),
                )
            )
    table = fits.BinTableHDU.from_columns(columns, name="SDSS_DEREDDENED_INPUTS")
    table.header["FLXUNIT"] = "uJy"
    table.header["DERED"] = True
    table.header["EXTCORR"] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path, overwrite=False)
    return ledger


def stage_assets(
    aux_archive: Path, workspace: Path, *, expected_aux_sha: str = AUX_SHA256
) -> dict[str, str]:
    aux_archive, workspace = Path(aux_archive), Path(workspace)
    if sha256_file(aux_archive) != expected_aux_sha:
        raise ValueError("PhosphorosAuxData SHA-256 mismatch")
    workspace.mkdir(parents=True, exist_ok=False)
    for directory in ("AxisPriors", "LuminosityFunctionCurves"):
        (workspace / "AuxiliaryData" / directory).mkdir(parents=True)
    selected = {f"Filters/{name}.dat" for name in FILTERS.values()}
    selected.add("SEDs/solar_spectrum.sed")
    selected.update(f"ReddeningCurves/{name}.dat" for name in DUST_LAWS)
    result: dict[str, str] = {}
    with tarfile.open(aux_archive, "r:xz") as archive:
        for member in archive:
            relative = PurePosixPath(member.name)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError(f"Unsafe archive member: {member.name}")
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Unsupported archive member: {member.name}")
            if relative.parts[0] != "AuxiliaryData_0.8":
                raise ValueError(f"Unexpected archive root: {member.name}")
            name = str(PurePosixPath(*relative.parts[1:]))
            if PurePosixPath(name).name.startswith("._"):
                continue
            base_sed = name.startswith("SEDs/COSMOS/") and name.endswith(".sed")
            if not member.isfile() or not (
                (base_sed and "_nodust" not in name) or name in selected
            ):
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Cannot read archive member: {member.name}")
            payload = source.read()
            destination = workspace / "AuxiliaryData" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(payload)
            result[name] = hashlib.sha256(payload).hexdigest()
    seds = {name for name in result if name.startswith("SEDs/COSMOS/")}
    if len(seds) != 31 or selected - result.keys():
        raise ValueError("Incomplete public COSMOS/SDSS resources")
    return result


def stage_prior(prior_file: Path, workspace: Path) -> str:
    if sha256_file(prior_file) != PRIOR_SHA256:
        raise ValueError("Luminosity prior SHA-256 mismatch")
    destination = (
        workspace
        / "AuxiliaryData"
        / "LuminosityFunctionCurves"
        / "PublicQ1"
        / prior_file.name
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with prior_file.open("rb") as source, destination.open("xb") as stream:
        shutil.copyfileobj(source, stream)
    return sha256_file(destination)


def z_config(group: str, axis: Sequence[float]) -> list[str]:
    values = np.asarray(axis, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Redshift grid requires finite one-dimensional knots")
    steps = np.diff(values)
    if (steps <= 0).any():
        raise ValueError("Redshift grid must be strictly increasing")
    if np.allclose(steps, steps[0], rtol=0, atol=1e-12):
        return [f"z-range-{group}={float(values[0])!r} {float(values[-1])!r} {steps[0]:.12g}"]
    return [f"z-value-{group}={value:.17g}" for value in values]


def _thread_count(value: int | str) -> int:
    if isinstance(value, str):
        if not value.isdecimal():
            raise ValueError("Phosphoros thread count must be a positive integer")
        value = int(value)
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError("Phosphoros allows one through eight CPU threads")
    return value


def model_grid_config(
    workspace: Path, z_axis: Sequence[float] = DEFAULT_Z_AXIS, threads: int = 2
) -> str:
    threads = _thread_count(threads)
    young = sorted(YOUNG_SEDS, key=lambda name: (-len(name), name))
    lines = [
        f"phosphoros-root={workspace}",
        f"catalog-type={CATALOG_TYPE}",
        f"thread-no={threads}",
        "cosmology-hubble-constant=67.74",
        "cosmology-omega-m=0.3089",
        "cosmology-omega-lambda=0.6911",
        "normalization-filter=SLOAN/SDSS.r",
        "normalization-solar-sed=solar_spectrum",
        "igm-absorption-type=INOUE",
        "igm-absorption-add-cgm=NO",
        f"output-model-grid={GRID_NAME}",
        "output-model-grid-format=BINARY",
    ]
    lines += [f"filter-name={name}" for name in FILTERS.values()]
    for group, included, excluded, laws, ebv in (
        ("early", EARLY_SEDS, young, ("SB_Calzetti",), "ebv-value-early=0.0"),
        ("young", young, EARLY_SEDS, DUST_LAWS, "ebv-range-young=0.0 0.5 0.05"),
    ):
        lines.append("sed-group-early=COSMOS" if group == "early" else "sed-group-young=COSMOS")
        lines += [f"sed-exclude-{group}=COSMOS/{name}" for name in excluded]
        lines += [f"reddening-curve-name-{group}={law}" for law in laws]
        lines.append(ebv)
        lines += z_config(group, z_axis)
        if not included:
            raise ValueError("Empty SED group")
    return "\n".join(lines) + "\n"


def redshift_config(workspace: Path, threads: int = 2) -> str:
    threads = _thread_count(threads)
    return "\n".join(
        [
            f"phosphoros-root={workspace}",
            f"catalog-type={CATALOG_TYPE}",
            f"thread-no={threads}",
            "normalization-filter=SLOAN/SDSS.r",
            "normalization-solar-sed=solar_spectrum",
            "cosmology-hubble-constant=67.74",
            "cosmology-omega-m=0.3089",
            "cosmology-omega-lambda=0.6911",
            "input-catalog-format=FITS",
            "source-id-column-name=OBJECT_ID",
            "missing-photometry-flag=-9.87654321e90",
            "enable-upper-limit=NO",
            f"model-grid-file={GRID_NAME}",
            "axes-collapse-type=BAYESIAN",
            "create-output-pdf=Z",
            "enable-error-adjustment=NO",
            "enable-photometric-correction=NO",
            "volume-prior=YES",
            "volume-prior-effectiveness=0.3",
            "luminosity-prior=YES",
            "luminosity-prior-effectiveness=1",
            "luminosity-prior-per-mpc3=NO",
            "luminosity-function-expressed-in-magnitude=YES",
            "luminosity-function-sed-group-1=All",
            "luminosity-function-min-z-1=0",
            "luminosity-function-max-z-1=6.01",
            "luminosity-function-curve-1=PublicQ1/Mr_flat_minus24_to0",
            "luminosity-sed-group-All="
            + ",".join(f"COSMOS/{name}" for name in (*EARLY_SEDS, *YOUNG_SEDS)),
            "Nz-prior=NO",
            "create-output-best-model=YES",
            "output-pdf-normalized=YES",
            "output-catalog-format=FITS",
            "scale-factor-marginalization-enabled=NO",
            "",
        ]
    )


def _run(command: list[str], log: Path, timeout: int = 7200, threads: int = 2) -> None:
    threads = _thread_count(threads)
    executable = Path(command[0])
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise PermissionError(f"Missing executable Core binary: {executable}")
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update(
        {
            "OMP_NUM_THREADS": str(threads),
            "OPENBLAS_NUM_THREADS": str(threads),
            "MKL_NUM_THREADS": str(threads),
            "NUMEXPR_NUM_THREADS": str(threads),
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    with log.open("x", encoding="utf-8") as stream:
        completed = subprocess.run(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=environment,
            cwd=log.parent,
            check=False,
            timeout=timeout,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"{executable.name} exited {completed.returncode}; inspect {log}")


def grid_qa(path: Path, z_axis: Sequence[float]) -> dict[str, Any]:
    with fits.open(path, memmap=False) as saved:
        table = saved[1]
        data = table.data
        seds = np.char.rstrip(np.asarray(data["SED"], dtype=str))
        counts = pd.Series(seds).value_counts()
        expected_counts = {
            **{f"COSMOS/{name}": len(z_axis) for name in EARLY_SEDS},
            **{f"COSMOS/{name}": 33 * len(z_axis) for name in YOUNG_SEDS},
        }
        if counts.to_dict() != expected_counts:
            raise ValueError("Model-grid SED counts differ from the frozen recipe")
        redshift = np.unique(np.asarray(data["Z"], dtype=np.float64))
        if not np.allclose(redshift, np.asarray(z_axis), rtol=0, atol=1e-9):
            raise ValueError("Model-grid redshift knots differ from the frozen recipe")
        flux_columns = [
            name.removesuffix("_error") for name in table.columns.names if name.endswith("_error")
        ]
        if len(flux_columns) != 5:
            raise ValueError("Model grid must contain five SDSS flux/error pairs")
        flux = np.column_stack([np.asarray(data[name], dtype=np.float64) for name in flux_columns])
        errors = np.column_stack(
            [np.asarray(data[f"{name}_error"], dtype=np.float64) for name in flux_columns]
        )
        if not np.isfinite(flux).all() or not np.isfinite(errors).all():
            raise ValueError("Invalid model-grid photometry")
        curve_width = int(str(table.columns["Reddening_Curve"].format).rstrip("A"))
        curve_labels = np.unique(
            np.char.rstrip(np.asarray(data["Reddening_Curve"], dtype=str))
        ).tolist()
        return {
            "n_rows": len(data),
            "n_models_per_redshift": 767,
            "redshift_knots": redshift.tolist(),
            "flux_columns": flux_columns,
            "export_columns": list(table.columns.names),
            "negative_flux_by_column": {
                name: int((flux[:, index] < 0).sum()) for index, name in enumerate(flux_columns)
            },
            "export_error_diagnostics": {
                f"{name}_error": {
                    "min": float(errors[:, index].min()),
                    "max": float(errors[:, index].max()),
                    "nonzero": int((errors[:, index] != 0).sum()),
                }
                for index, name in enumerate(flux_columns)
            },
            "dust_laws_from_config": list(DUST_LAWS),
            "export_reddening_curve_labels": curve_labels,
            "export_label_width": curve_width,
            "export_label_truncated": any(len(law) > curve_width for law in DUST_LAWS),
        }


def prepare_grid(
    *,
    aux_archive: Path,
    workspace: Path,
    executable_dir: Path,
    expected_aux_sha: str = AUX_SHA256,
    z_axis: Sequence[float] = DEFAULT_Z_AXIS,
    threads: int = 2,
    prior_file: Path | None = None,
) -> Path:
    threads = _thread_count(threads)
    aux_archive, workspace, executable_dir = (
        Path(aux_archive),
        Path(workspace),
        Path(executable_dir),
    )
    assets = stage_assets(aux_archive, workspace, expected_aux_sha=expected_aux_sha)
    prior_sha256 = stage_prior(prior_file or DEFAULT_PRIOR_FILE, workspace)
    products = workspace / "IntermediateProducts" / CATALOG_TYPE
    products.mkdir(parents=True)
    mapping = (
        "# Filter, Flux Column, Error Column, Upper Limit/error ratio, "
        "Convert from MAG, Filter Shift\n"
    )
    mapping += "".join(
        f"{name} FLUX_{band.upper()} FLUXERR_{band.upper()} 3 0 NONE\n"
        for band, name in FILTERS.items()
    )
    (products / "filter_mapping.txt").write_text(mapping, encoding="utf-8")
    model_config = workspace / "model_grid.conf"
    engine_config = workspace / "redshifts.conf"
    model_config.write_text(
        model_grid_config(workspace, z_axis, threads=threads), encoding="utf-8"
    )
    engine_config.write_text(redshift_config(workspace, threads=threads), encoding="utf-8")
    record_config(model_config)
    record_config(engine_config)
    grid = products / "ModelGrids" / GRID_NAME
    _run(
        [
            str(executable_dir / "PhosphorosComputeModelGrid"),
            f"--config-file={model_config}",
            f"--phosphoros-root={workspace}",
            f"--thread-no={threads}",
            f"--log-file={workspace / 'model_grid_engine.log'}",
        ],
        workspace / "model_grid_stdout.log",
        threads=threads,
    )
    if not grid.is_file():
        raise FileNotFoundError(grid)
    export = workspace / "grid_export.fits"
    _run(
        [
            str(executable_dir / "PhzModelGrid2Fits"),
            f"--phosphoros-root={workspace}",
            f"--catalog-type={CATALOG_TYPE}",
            f"--model-grid-file={GRID_NAME}",
            f"--output-file={export}",
            "--squash",
        ],
        workspace / "grid_export_stdout.log",
        threads=threads,
    )
    qa = grid_qa(export, z_axis)
    write_json(
        workspace / "grid_receipt.json",
        {
            "status": "COMPLETE",
            "threads": threads,
            **qa,
            "model_grid_sha256": sha256_file(grid),
            "grid_export_sha256": sha256_file(export),
            "model_config_sha256": sha256_file(model_config),
            "redshift_config_sha256": sha256_file(engine_config),
            "filter_mapping_sha256": sha256_file(products / "filter_mapping.txt"),
            "aux_archive_sha256": expected_aux_sha,
            "assets_sha256": assets,
            "prior_file_sha256": prior_sha256,
            "priors": dict(PHOSPHOROS_PRIORS),
            "binaries_sha256": {
                name: sha256_file(executable_dir / name)
                for name in ("PhosphorosComputeModelGrid", "PhzModelGrid2Fits")
            },
        },
    )
    return grid


def compute_metrics(
    z_spec: npt.NDArray[np.float64], z_pred: npt.NDArray[np.float64]
) -> dict[str, float | int]:
    delta = (z_pred - z_spec) / (1.0 + z_spec)
    bias = float(np.median(delta))
    outliers = int(np.count_nonzero(np.abs(delta) >= 0.15))
    return {
        "n_objects": len(z_spec),
        "nmad": 1.4826 * float(np.median(np.abs(delta - bias))),
        "bias": bias,
        "outlier_fraction": outliers / len(z_spec),
        "outlier_percent": 100.0 * outliers / len(z_spec),
        "n_outliers": outliers,
    }


def prepare_dataset(
    *,
    data_root: Path,
    dataset: str,
    out_dir: Path,
    workspace: Path,
    executable_dir: Path,
    max_rows: int | None = None,
    threads: int = 2,
) -> Path:
    threads = _thread_count(threads)
    data_root, out_dir, workspace, executable_dir = map(
        Path, (data_root, out_dir, workspace, executable_dir)
    )
    grid_receipt = json.loads((workspace / "grid_receipt.json").read_text(encoding="utf-8"))
    grid = workspace / "IntermediateProducts" / CATALOG_TYPE / "ModelGrids" / GRID_NAME
    if grid_receipt["model_grid_sha256"] != sha256_file(grid):
        raise ValueError("Model grid differs from its receipt")
    axis = np.asarray(grid_receipt["redshift_knots"], dtype=np.float64)
    executable = executable_dir / "PhosphorosComputeRedshifts"
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise PermissionError(f"Missing executable Core binary: {executable}")
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=False)
    metrics: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {}
    coverage: dict[str, Any] = {}
    for split in ("B", "C", "D"):
        source = template_path(data_root, dataset, split)
        frame = read_template_catalog(source)
        if max_rows is not None:
            frame = frame.iloc[:max_rows].copy()
        catalog = out_dir / "inputs" / f"{split}.fits"
        ledger = write_core_inputs(sdss_asinh_to_flux(frame), catalog, split)
        if not ledger.eligible.any():
            raise ValueError(f"No eligible photometry in {dataset}/{split}")
        ledger.to_parquet(out_dir / f"{split}_ledger.parquet", index=False)
        results = out_dir / "execution" / split / "results"
        _run(
            [
                str(executable),
                f"--config-file={workspace / 'redshifts.conf'}",
                f"--input-catalog-file={catalog}",
                f"--phz-output-dir={results}",
                f"--thread-no={threads}",
                "--input-buffer-size=32",
                f"--log-file={out_dir / 'execution' / split / 'engine.log'}",
            ],
            out_dir / "execution" / split / "stdout.log",
            threads=threads,
        )
        native = results / "phz_cat.fits"
        with fits.open(catalog, memmap=False) as saved:
            ids = np.asarray(saved[1].data["OBJECT_ID"], dtype=np.int64)
        points = posterior(native, ids, axis)
        engine = ledger.loc[ledger.eligible].merge(
            points, on="object_id", how="left", validate="one_to_one"
        )
        if len(engine) != int(ledger.eligible.sum()):
            raise ValueError(f"Core identity mismatch for {dataset}/{split}")
        engine["z_pred"] = engine.ppub_median
        engine = engine[PREDICTION_COLUMNS]
        engine.to_parquet(out_dir / f"{split}_engine.parquet", index=False)
        accepted = engine.pdf_status.eq(0) & np.isfinite(engine.z_pred)
        prediction = engine.loc[accepted].copy()
        prediction_path = out_dir / f"{split}_predictions.parquet"
        prediction.to_parquet(prediction_path, index=False)
        metrics.append(
            {
                "dataset": dataset,
                "model": "phosphoros",
                "split": split,
                **compute_metrics(
                    prediction.z_spec.to_numpy(dtype=np.float64),
                    prediction.z_pred.to_numpy(dtype=np.float64),
                ),
                "prediction_sha256": sha256_file(prediction_path),
            }
        )
        artifacts[split] = {
            "source_catalog_sha256": sha256_file(source),
            "input_catalog_sha256": sha256_file(catalog),
            "native_output_sha256": sha256_file(native),
            "engine_predictions_sha256": sha256_file(out_dir / f"{split}_engine.parquet"),
            "core_binary_sha256": sha256_file(executable),
        }
        coverage[split] = {
            "catalogue": len(ledger),
            "eligible": int(ledger.eligible.sum()),
            "finite": len(prediction),
        }
    pd.DataFrame(metrics).to_csv(out_dir / "metrics.csv", index=False)
    write_json(
        out_dir / "complete.json",
        {
            "status": "COMPLETE",
            "dataset": dataset,
            "galactic_correction": "disabled_dereddened_inputs",
            "photometry": "SDSS dereddened asinh modelMag/modelMagErr to signed AB uJy",
            "flux_error_rule": "sigma_F = (ln(10)/2.5) * sigma_m * sqrt(F^2 + (2*b*F0)^2)",
            "ab_zero_ujy": AB_ZERO_UJY,
            "softening": SOFTENING,
            "grid": grid_receipt,
            "grid_receipt_sha256": sha256_file(workspace / "grid_receipt.json"),
            "priors": dict(PHOSPHOROS_PRIORS),
            "threads": threads,
            "source_sha256": sha256_file(Path(__file__)),
            "artifacts": artifacts,
            "coverage": coverage,
            "seconds": time.monotonic() - started,
        },
    )
    write_json(out_dir / "audit.json", audit_dataset(data_root, dataset, out_dir, workspace))
    return out_dir


def audit_dataset(data_root: Path, dataset: str, out_dir: Path, workspace: Path) -> dict[str, Any]:
    data_root, out_dir, workspace = Path(data_root), Path(out_dir), Path(workspace)
    complete = json.loads((out_dir / "complete.json").read_text(encoding="utf-8"))
    if complete["status"] != "COMPLETE" or complete["dataset"] != dataset:
        raise ValueError("Incomplete Phosphoros run or dataset mismatch")
    if complete["galactic_correction"] != "disabled_dereddened_inputs":
        raise ValueError("Unexpected Galactic-correction policy")
    if complete["priors"] != PHOSPHOROS_PRIORS:
        raise ValueError("Phosphoros prior policy differs from the frozen recipe")
    if complete["source_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("Phosphoros source differs from the executed snapshot")
    if complete["grid_receipt_sha256"] != sha256_file(workspace / "grid_receipt.json"):
        raise ValueError("Grid receipt changed during inference")
    metrics = pd.read_csv(out_dir / "metrics.csv").set_index("split")
    if set(metrics.index) != {"B", "C", "D"}:
        raise ValueError("Expected Phosphoros B/C/D metrics")
    for split in ("B", "C", "D"):
        ledger = pd.read_parquet(out_dir / f"{split}_ledger.parquet")
        engine = pd.read_parquet(out_dir / f"{split}_engine.parquet")
        prediction = pd.read_parquet(out_dir / f"{split}_predictions.parquet")
        identity = ["object_id", "catalog_row", "split", "z_spec"]
        if not engine[identity].equals(
            ledger.loc[ledger.eligible, identity].reset_index(drop=True)
        ):
            raise ValueError(f"Phosphoros identity/reference mismatch for {dataset}/{split}")
        accepted = engine.pdf_status.eq(0) & np.isfinite(engine.z_pred)
        if not prediction.equals(engine.loc[accepted].reset_index(drop=True)):
            raise ValueError(f"Phosphoros failed-posterior policy mismatch for {dataset}/{split}")
        saved = metrics.loc[split]
        if saved["prediction_sha256"] != sha256_file(out_dir / f"{split}_predictions.parquet"):
            raise ValueError(f"Phosphoros prediction hash mismatch for {dataset}/{split}")
        replay = compute_metrics(
            prediction.z_spec.to_numpy(dtype=np.float64),
            prediction.z_pred.to_numpy(dtype=np.float64),
        )
        for key in (
            "n_objects",
            "nmad",
            "bias",
            "outlier_fraction",
            "outlier_percent",
            "n_outliers",
        ):
            if not np.isclose(float(saved[key]), float(replay[key]), rtol=0, atol=1e-12):
                raise ValueError(f"Phosphoros metric mismatch for {dataset}/{split}/{key}")
        artifacts = complete["artifacts"][split]
        if artifacts["source_catalog_sha256"] != sha256_file(
            template_path(data_root, dataset, split)
        ):
            raise ValueError(f"Phosphoros source changed for {dataset}/{split}")
        native = out_dir / "execution" / split / "results" / "phz_cat.fits"
        if artifacts["native_output_sha256"] != sha256_file(native):
            raise ValueError(f"Native Phosphoros output changed for {dataset}/{split}")
        if artifacts["engine_predictions_sha256"] != sha256_file(
            out_dir / f"{split}_engine.parquet"
        ):
            raise ValueError(f"Engine predictions changed for {dataset}/{split}")
    return {"status": "PASS", "rows": 3, "coverage": complete["coverage"]}
