from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from astropy.io import fits

from lib.config import load_flow
from runtime.pipeline import run_config

SOURCE = Path(__file__).resolve().parents[1] / "photoz" / "methods" / "teddy_happy_phosphoros.py"
SPEC = importlib.util.spec_from_file_location("teddy_happy_phosphoros_tested", SOURCE)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)

EARLY = [f"Ell{i}_A_0" for i in range(1, 8)] + ["S0_A_0"]
YOUNG = [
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
] + [f"SB{i}_A_0" for i in range(12)]
LAWS = ["SMC_Prevot", "SB_Calzetti", "SB_Calzetti_mod"]


def required(name: str) -> Any:
    value = getattr(runner, name, None)
    if value is None:
        raise AssertionError(f"Missing adapter API: {name}")
    return value


def write_catalog(path: Path, rows: list[tuple[int, float, bool]]) -> None:
    lines = ["# id u g r i z uErr gErr rErr iErr zErr redshift redshiftErr\n"]
    for object_id, redshift, valid in rows:
        magnitude = 20.0 if valid else float("nan")
        photometry = " ".join([str(magnitude)] * 5 + ["0.1"] * 5)
        lines.append(f"{object_id} {photometry} {redshift} 0.0001\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def write_aux(path: Path) -> str:
    names = [f"SEDs/COSMOS/{name}.sed" for name in EARLY + YOUNG]
    names += [f"Filters/SLOAN/SDSS.{band}.dat" for band in "ugriz"]
    names += ["SEDs/solar_spectrum.sed"]
    names += [f"ReddeningCurves/{name}.dat" for name in LAWS]
    with tarfile.open(path, "w:xz") as archive:
        for name in names:
            payload = b"1000 1\n"
            info = tarfile.TarInfo(f"AuxiliaryData_0.8/{name}")
            info.size = len(payload)
            archive.addfile(info, __import__("io").BytesIO(payload))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TeddyHappyPhosphorosTests(unittest.TestCase):
    def setUp(self) -> None:
        self.axis = (0.0, 0.1)
        self.calls: list[list[str]] = []

    def fake_core(
        self, command: list[str], log: Path, timeout: int = 7200, threads: int = 2
    ) -> None:
        self.assertEqual(timeout, 7200)
        self.assertEqual(threads, 2)
        self.calls.append(command)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("synthetic Core\n", encoding="utf-8")

        def option(name: str) -> str:
            prefix = f"--{name}="
            return next(item[len(prefix) :] for item in command if item.startswith(prefix))

        executable = Path(command[0]).name
        if executable == "PhosphorosComputeModelGrid":
            root = Path(option("phosphoros-root"))
            output = root / "IntermediateProducts/TeddyHappySDSS/ModelGrids/sdss_cosmos31.dat"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"synthetic-grid")
            return
        if executable == "PhzModelGrid2Fits":
            rows = []
            for redshift in self.axis:
                rows += [("COSMOS/" + name, "SB_Calzetti", 0.0, redshift) for name in EARLY]
                for law in LAWS:
                    for ebv_index in range(11):
                        rows += [
                            ("COSMOS/" + name, law, ebv_index / 20, redshift)
                            for name in YOUNG
                        ]
            columns = [
                fits.Column(name="SED", format="32A", array=[r[0] for r in rows]),
                fits.Column(name="Reddening_Curve", format="11A", array=[r[1] for r in rows]),
                fits.Column(name="E(B-V)", format="D", array=[r[2] for r in rows]),
                fits.Column(name="Z", format="D", array=[r[3] for r in rows]),
            ]
            for band in "ugriz":
                columns.append(
                    fits.Column(name=f"SLOAN_SDSS_{band}", format="D", array=np.ones(len(rows)))
                )
                columns.append(
                    fits.Column(
                        name=f"SLOAN_SDSS_{band}_error",
                        format="D",
                        array=np.ones(len(rows)) if band == "u" else np.zeros(len(rows)),
                    )
                )
            fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns)]).writeto(
                option("output-file")
            )
            return
        if executable == "PhosphorosComputeRedshifts":
            with fits.open(option("input-catalog-file"), memmap=False) as source:
                ids = np.asarray(source[1].data["OBJECT_ID"], dtype=np.int64)
            pdf = np.tile(np.linspace(0.25, 0.75, len(self.axis)), (len(ids), 1))
            columns = [
                fits.Column(name="ID", format="K", array=ids),
                fits.Column(name="Z-1D-PDF", format=f"{len(self.axis)}D", array=pdf),
                fits.Column(name="1DPDF-Peak-Z", format="D", array=np.full(len(ids), 0.1)),
                fits.Column(name="Z", format="D", array=np.full(len(ids), 0.1)),
                fits.Column(name="Missing-data-flag", format="L", array=np.zeros(len(ids))),
            ]
            table = fits.BinTableHDU.from_columns(columns)
            table.header["COMMENT"] = "Z-BINS : {" + ",".join(map(str, self.axis)) + "}"
            output = Path(option("phz-output-dir")) / "phz_cat.fits"
            output.parent.mkdir(parents=True, exist_ok=True)
            fits.HDUList([fits.PrimaryHDU(), table]).writeto(output)
            return
        raise AssertionError(command)

    def test_adapter_source_exists(self) -> None:
        self.assertTrue(SOURCE.is_file(), "Teddy/Happy Phosphoros adapter is missing")

    def test_template_paths_cover_native_extensions(self) -> None:
        root = Path("catalogues")
        self.assertEqual(
            required("template_path")(root, "teddy", "B"),
            root / "Teddy/forTemplateBased/teddyT_B.cat",
        )
        self.assertEqual(
            required("template_path")(root, "happy", "B"),
            root / "Happy/forTemplateBased/happyT_B",
        )

    def test_flux_conversion_and_truth_free_int64_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "teddyT_B"
            object_id = 1237645879562928805
            write_catalog(source, [(object_id, 0.1, True), (20, 0.2, True), (20, 0.3, True)])
            frame = required("read_template_catalog")(source)
            self.assertEqual(frame.object_id.tolist(), [object_id, 20])
            for band in "ugriz":
                frame[band] = 0.0
            converted = required("sdss_asinh_to_flux")(frame)
            ledger = required("write_core_inputs")(converted, root / "input.fits", "B")
            self.assertTrue(ledger.eligible.all())
            with fits.open(root / "input.fits", memmap=False) as saved:
                self.assertEqual(
                    set(saved[1].columns.names),
                    {
                        "OBJECT_ID",
                        *(f"{p}_{b.upper()}" for p in ("FLUX", "FLUXERR") for b in "ugriz"),
                    },
                )
                self.assertEqual(int(saved[1].data["OBJECT_ID"][0]), object_id)
                a = np.log(10) / 2.5
                b, f0 = 1.4e-10, 3767.04e6
                expected = 2 * b * f0 * np.sinh(-np.log(b))
                np.testing.assert_allclose(saved[1].data["FLUX_U"][0], expected, rtol=1e-14)
                np.testing.assert_allclose(
                    saved[1].data["FLUXERR_U"][0],
                    a * 0.1 * np.sqrt(expected**2 + (2 * b * f0) ** 2),
                    rtol=1e-14,
                )
                self.assertNotIn("GAL_EBV", saved[1].columns.names)
                self.assertNotIn("z_spec", saved[1].columns.names)

    def test_assets_and_configs_disable_second_galactic_correction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "aux.tar.xz"
            digest = write_aux(archive)
            workspace = root / "workspace"
            staged = required("stage_assets")(archive, workspace, expected_aux_sha=digest)
            self.assertEqual(len(staged), 40)
            required("stage_prior")(runner.DEFAULT_PRIOR_FILE, workspace)
            self.assertTrue((workspace / "AuxiliaryData/AxisPriors").is_dir())
            self.assertTrue((workspace / "AuxiliaryData/LuminosityFunctionCurves").is_dir())
            model = required("model_grid_config")(workspace)
            self.assertIn("filter-name=SLOAN/SDSS.u", model)
            self.assertIn("z-range-early=0.0 6.0 0.01", model)
            self.assertIn("thread-no=8", required("model_grid_config")(workspace, threads=8))
            self.assertIn("thread-no=8", required("redshift_config")(workspace, threads=8))
            self.assertIn("thread-no=8", required("model_grid_config")(workspace, threads="8"))
            self.assertEqual(model.count("sed-group-"), 2)
            self.assertEqual(model.count("sed-exclude-"), 31)
            redshift = required("redshift_config")(workspace)
            self.assertIn("normalization-filter=SLOAN/SDSS.r", redshift)
            self.assertIn("normalization-solar-sed=solar_spectrum", redshift)
            self.assertNotIn("galactic-correction-coefficient-grid-file", redshift)
            self.assertNotIn("dust-column-density-column-name", redshift)
            self.assertIn("luminosity-prior=YES", redshift)
            self.assertIn("luminosity-prior-effectiveness=1", redshift)
            self.assertIn("volume-prior=YES", redshift)
            self.assertIn("volume-prior-effectiveness=0.3", redshift)
            self.assertIn("Nz-prior=NO", redshift)
            self.assertIn("luminosity-function-curve-1=PublicQ1/Mr_flat_minus24_to0", redshift)
            prior = (
                workspace
                / "AuxiliaryData/LuminosityFunctionCurves"
                / "PublicQ1/Mr_flat_minus24_to0.dat"
            )
            self.assertTrue(prior.is_file())
            self.assertEqual(
                hashlib.sha256(prior.read_bytes()).hexdigest(),
                "19cf98081679cd4f4360b597e94b16b5bc03d66677b20deb2ddf7ca169ffe6ab",
            )

    def test_asinh_negative_flux_is_retained(self) -> None:
        frame = pd.DataFrame(
            {
                "object_id": [1237645943979639159],
                "catalog_row": [0],
                "z_spec": [0.5],
                **{band: [24.937649 if band == "u" else 20.0] for band in "ugriz"},
                **{f"{band}Err": [0.510682 if band == "u" else 0.1] for band in "ugriz"},
            }
        )
        converted = required("sdss_asinh_to_flux")(frame)
        self.assertAlmostEqual(converted.flux_u.iloc[0], -0.2981630610353027, places=12)
        self.assertAlmostEqual(converted.fluxerr_u.iloc[0], 0.5155584458193894, places=12)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.fits"
            ledger = required("write_core_inputs")(converted, path, "D")
            self.assertTrue(ledger.eligible.all())
            self.assertTrue((ledger.n_valid_bands == 5).all())
            with fits.open(path, memmap=False) as saved:
                self.assertLess(saved[1].data["FLUX_U"][0], 0)
                self.assertGreater(saved[1].data["FLUXERR_U"][0], 0)

    def test_prefect_grid_and_three_split_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aux = root / "aux.tar.xz"
            aux_sha = write_aux(aux)
            binaries = root / "bin"
            binaries.mkdir()
            for name in (
                "PhosphorosComputeModelGrid",
                "PhzModelGrid2Fits",
                "PhosphorosComputeRedshifts",
            ):
                path = binaries / name
                path.write_bytes(b"synthetic")
                path.chmod(0o755)
            data = root / "Teddy" / "forTemplateBased"
            for split in "BCD":
                write_catalog(
                    data / f"teddyT_{split}.cat",
                    [
                        (1237645879562928805, 0.1, True),
                        (22, 0.2, True),
                        (33, 0.3, False),
                    ],
                )
            workspace = root / "workspace"
            grid = workspace / "IntermediateProducts/TeddyHappySDSS/ModelGrids/sdss_cosmos31.dat"
            export = workspace / "grid_export.fits"
            receipt = workspace / "grid_receipt.json"
            out = root / "predictions"
            predictions = [out / f"{split}_predictions.parquet" for split in "BCD"]
            config = {
                "name": "synthetic Phosphoros",
                "output": str(root / "pipeline"),
                "task": "photoz.report:PHOTOZ",
                "cache": False,
                "preparation": {
                    "grid": {
                        "action": f"{runner.__name__}:prepare_grid",
                        "params": {
                            "aux_archive": str(aux),
                            "workspace": str(workspace),
                            "executable_dir": str(binaries),
                            "expected_aux_sha": aux_sha,
                            "z_axis": list(self.axis),
                        },
                        "inputs": [str(aux)],
                        "outputs": [str(grid), str(export), str(receipt)],
                    },
                    "predictions": {
                        "action": f"{runner.__name__}:prepare_dataset",
                        "needs": ["grid"],
                        "params": {
                            "data_root": str(root),
                            "dataset": "teddy",
                            "out_dir": str(out),
                            "workspace": str(workspace),
                            "executable_dir": str(binaries),
                        },
                        "inputs": [str(receipt)],
                        "outputs": [
                            *map(str, predictions),
                            str(out / "metrics.csv"),
                            str(out / "complete.json"),
                            str(out / "audit.json"),
                        ],
                    },
                },
                "methods": {
                    f"phosphoros_{split}": {
                        "kind": "saved",
                        "predictions": str(out / f"{split}_predictions.parquet"),
                        "split": split,
                        "report": {
                            "id_column": "object_id",
                            "truth_column": "z_spec",
                            "prediction_column": "z_pred",
                        },
                    }
                    for split in "BCD"
                },
            }
            flow = root / "flow.yaml"
            flow.write_text(yaml.safe_dump(config), encoding="utf-8")
            required("_run")
            with patch.object(runner, "_run", side_effect=self.fake_core):
                result = run_config(load_flow(flow))
            self.assertEqual(len(self.calls), 5)
            self.assertEqual(len(pd.read_csv(result / "metrics.csv")), 3)
            self.assertTrue((result / "report.html").is_file())
            complete = json.loads((out / "complete.json").read_text())
            self.assertEqual(complete["galactic_correction"], "disabled_dereddened_inputs")
            self.assertEqual(complete["grid"]["n_rows"], 1534)
            self.assertEqual(complete["grid"]["dust_laws_from_config"], LAWS)
            self.assertEqual(complete["priors"], {"volume": 0.3, "luminosity": 1.0, "nz": False})
            self.assertTrue(complete["grid"]["export_label_truncated"])
            self.assertEqual(json.loads((out / "audit.json").read_text())["status"], "PASS")
            for split in "BCD":
                frame = pd.read_parquet(out / f"{split}_predictions.parquet")
                self.assertEqual(frame.object_id.tolist(), [1237645879562928805, 22])
                np.testing.assert_allclose(frame.z_pred, 0.1)
            fingerprints = json.loads((result / "report-data.json").read_text())["metadata"][
                "preparation"
            ]
            self.assertEqual(
                set(fingerprints["predictions"]),
                {
                    *map(str, predictions),
                    str(out / "metrics.csv"),
                    str(out / "complete.json"),
                    str(out / "audit.json"),
                },
            )


if __name__ == "__main__":
    unittest.main()
