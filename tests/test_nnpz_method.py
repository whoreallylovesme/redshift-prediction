from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import TestCase
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
import yaml
from astropy.io import fits
from scipy.optimize import minimize_scalar

from lib.report.posterior_metadata import PosteriorMetadata
from photoz.methods import nnpz


class NnpzConfigurationTests(TestCase):
    def test_dr1_defaults_and_release_variance_convention(self) -> None:
        cfg = nnpz.NnpzConfig()
        self.assertEqual(cfg.neighbors, 30)
        self.assertEqual(cfg.amplitude_mu, 0.04)
        self.assertEqual(cfg.amplitude_sigma, 0.2)
        self.assertEqual(cfg.amplitude_max_offset_mag, 1.5)
        self.assertEqual(cfg.prior_floor, 1e-10)
        self.assertEqual(cfg.neighbor_weight_floor, 1e-3)
        self.assertEqual(cfg.smoothing_sigma, 0.02)
        self.assertEqual(cfg.systematic_flux_fraction, 0.02)
        self.assertTrue(cfg.systematic_as_variance)
        flux = np.array([2.0, -3.0])
        error = np.array([0.5, 1.0])
        np.testing.assert_allclose(
            nnpz.target_variance(flux, error, cfg),
            error**2 + cfg.systematic_flux_fraction * np.abs(flux),
        )
        corrected = cfg.model_copy(update={"systematic_as_variance": False})
        np.testing.assert_allclose(
            nnpz.target_variance(flux, error, corrected),
            error**2 + (corrected.systematic_flux_fraction * flux) ** 2,
        )
        np.testing.assert_allclose(nnpz.DR1_REDSHIFT_GRID, np.linspace(0, 6, 601))
        negative_error = nnpz.target_variance(
            np.array([1.0]), np.array([-0.1]), corrected
        )
        self.assertTrue(np.isnan(negative_error[0]))


class NnpzNeighborTests(TestCase):
    def test_pair_weights_match_independent_posterior_optimization(self) -> None:
        cfg = nnpz.NnpzConfig(systematic_flux_fraction=0.0)
        reference = np.array(
            [[1.0, 2.0, 4.0], [1.0, 1.0, 1.0], [2.0, 1.0, 0.5]], dtype=float
        )
        target = np.array([2.2, 1.8, 3.0])
        error = np.array([0.2, 0.3, 0.4])
        variance = nnpz.target_variance(target, error, cfg)
        variance[1] = np.inf
        reference[2, 0] = np.nan
        reference_weight = np.array([1.0, 0.5, 2.0])
        log_weight, scale = nnpz.match_target(
            reference, target, variance, reference_weight, cfg
        )
        lo = np.log(10 ** (-cfg.amplitude_max_offset_mag / 2.5))
        hi = np.log(10 ** (cfg.amplitude_max_offset_mag / 2.5))
        for i, ref in enumerate(reference):
            valid = np.isfinite(ref) & np.isfinite(variance)

            def objective(
                x: float, ref: np.ndarray = ref, valid: np.ndarray = valid, i: int = i
            ) -> float:
                amplitude = np.exp(x)
                chi2 = np.sum((amplitude * ref[valid] - target[valid]) ** 2 / variance[valid])
                prior = (
                    np.exp(-((x - cfg.amplitude_mu) ** 2) / (2 * cfg.amplitude_sigma**2))
                    / (amplitude * cfg.amplitude_sigma * np.sqrt(2 * np.pi))
                )
                if prior < cfg.prior_floor:
                    return np.inf
                return float(0.5 * chi2 - np.log(prior) - np.log(reference_weight[i]))

            expected = minimize_scalar(
                objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}
            )
            self.assertAlmostEqual(scale[i], np.exp(expected.x), places=7)
            self.assertAlmostEqual(log_weight[i], -expected.fun, places=7)

    def test_zero_reference_weight_is_excluded_without_warning(self) -> None:
        cfg = nnpz.NnpzConfig(systematic_flux_fraction=0.0)
        with catch_warnings():
            simplefilter("error")
            log_weight, _ = nnpz.match_target(
                np.array([[1.0]]), np.array([1.0]), np.array([0.1]), np.array([0.0]), cfg
            )
        self.assertEqual(log_weight[0], -np.inf)

    def test_optimizer_chooses_global_minimum_across_multiple_basins(self) -> None:
        cfg = nnpz.NnpzConfig(systematic_flux_fraction=0.0)
        a = np.array([0.061360784285703365])
        b = np.array([9.210002177421403])
        c = np.array([183.6410237876121])
        actual = nnpz.optimize_amplitudes(a, b, c, cfg)[0]
        lo, hi = nnpz.amplitude_bounds(cfg)
        grid = np.linspace(lo, hi, 2001)
        values, _, _ = nnpz._objective(
            grid, np.full_like(grid, a[0]), np.full_like(grid, b[0]), np.full_like(grid, c[0]), cfg
        )
        expected = np.exp(grid[np.argmin(values)])
        self.assertAlmostEqual(actual, expected, places=2)

    def test_selection_uses_weights_flags_and_effective_count(self) -> None:
        cfg = nnpz.NnpzConfig(neighbors=30)
        log_weight = -np.arange(35, dtype=float) * 0.1
        selection = nnpz.select_neighbors(log_weight, np.ones(35), cfg)
        np.testing.assert_array_equal(selection.indices, np.arange(30)[None, :])
        self.assertEqual(selection.flags, 0)
        expected_neff = np.exp(log_weight[:30]).sum() ** 2 / np.exp(2 * log_weight[:30]).sum()
        self.assertAlmostEqual(selection.effective_neighbors, expected_neff)
        low = nnpz.select_neighbors(np.full(35, np.log(1e-4)), np.ones(35), cfg)
        self.assertEqual(low.flags, 1)
        empty = nnpz.select_neighbors(np.full(35, -np.inf), np.ones(35), cfg)
        self.assertEqual(empty.flags, 1)
        self.assertEqual(empty.effective_neighbors, 0.0)


class NnpzPosteriorTests(TestCase):
    def test_coadd_is_normalized_weighted_average_and_median_is_on_grid(self) -> None:
        grid = nnpz.DR1_REDSHIFT_GRID
        reference_pdf = np.zeros((2, len(grid)))
        reference_pdf[0, 100] = 1.0
        reference_pdf[1, 200] = 1.0
        cfg = nnpz.NnpzConfig(neighbors=2, smoothing_sigma=0.0)
        selection = nnpz.select_neighbors(np.log([1.0, 3.0]), np.ones(2), cfg)
        pdf = nnpz.coadd_posteriors(reference_pdf, grid, selection, cfg)[0]
        expected = np.zeros(len(grid))
        expected[[100, 200]] = [0.25, 0.75]
        expected /= np.trapezoid(expected, grid)
        np.testing.assert_allclose(pdf, expected, atol=1e-12)
        summary = nnpz.posterior_summary(grid, pdf)
        self.assertAlmostEqual(summary["phz_median"][0], 1.99 + 0.01 * 2 / 3, places=6)
        self.assertTrue(np.isclose(np.trapezoid(pdf, grid), 1.0))

    def test_smoothing_matches_official_boundary_behavior(self) -> None:
        grid = nnpz.DR1_REDSHIFT_GRID
        reference_pdf = np.zeros((1, len(grid)))
        reference_pdf[0, 0] = 1.0
        cfg = nnpz.NnpzConfig(neighbors=1, smoothing_sigma=0.2)
        selection = nnpz.select_neighbors(np.array([0.0]), np.array([1.0]), cfg)
        pdf = nnpz.coadd_posteriors(reference_pdf, grid, selection, cfg)[0]
        from scipy.stats import norm

        source = reference_pdf[0] / np.trapezoid(reference_pdf[0], grid)
        kernel = norm.pdf(grid, loc=grid[len(grid) // 2], scale=cfg.smoothing_sigma)
        kernel /= kernel.sum()
        expected = np.convolve(source, kernel, mode="same")
        np.testing.assert_allclose(pdf, expected, atol=1e-12)
        self.assertLess(float(np.trapezoid(pdf, grid)), 1.0)

    def test_smoothing_preserves_pdf_normalization(self) -> None:
        grid = (np.arange(601, dtype=np.float32) / 100).astype(np.float64)
        reference_pdf = np.zeros((1, len(grid)))
        reference_pdf[0, 300] = 1.0
        cfg = nnpz.NnpzConfig(neighbors=1)
        selection = nnpz.select_neighbors(np.array([0.0]), np.array([1.0]), cfg)
        pdf = nnpz.coadd_posteriors(reference_pdf, grid, selection, cfg)[0]
        self.assertGreater(pdf[299], 0.0)
        self.assertGreater(pdf[301], 0.0)
        self.assertAlmostEqual(float(np.trapezoid(pdf, grid)), 1.0, places=10)


class NnpzReferenceIoTests(TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.grid = np.array([0.0, 1.0, 2.0, 3.0])
        index = np.array(
            [(20, 0.5, 1, 2), (10, 2.0, 1, 1)],
            dtype=[("id", "<i8"), ("weight", "<f4"), ("pdz_file", "<i8"), ("pdz_offset", "<i8")],
        )
        np.save(self.root / "index.npy", index)
        pdz = np.zeros((3, 4))
        pdz[0] = self.grid
        pdz[1, 1] = 1.0
        pdz[2, 2] = 1.0
        np.save(self.root / "pdz_data_1.npy", pdz)
        table = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="ID", format="K", array=[10, 20]),
                fits.Column(name="u", format="D", array=[1.0, 2.0]),
                fits.Column(name="u_ERR", format="D", array=[100.0, 100.0]),
                fits.Column(name="VIS", format="D", array=[2.0, 1.0]),
                fits.Column(name="VIS_ERR", format="D", array=[100.0, 100.0]),
                fits.Column(name="u_EBV_CORR", format="D", array=[0.0, 1.0]),
                fits.Column(name="VIS_EBV_CORR", format="D", array=[0.0, 1.0]),
            ],
            name="NNPZ_PHOTOMETRY",
        )
        table.header["PHOTYPE"] = "F_nu_uJy"
        fits.HDUList([fits.PrimaryHDU(), table]).writeto(self.root / "photometry.fits")
        self.reference: dict[str, Any] = {
            "directory": str(self.root),
            "photometry": "photometry.fits",
            "index": "index.npy",
            "pdz_pattern": "pdz_data_{}.npy",
            "bands": ["u", "VIS"],
        }

    def test_reddening_matches_official_flux_projection(self) -> None:
        flux = np.array([[100.0, 50.0], [100.0, 50.0]])
        correction = np.array([[1.0, 2.0], [0.0, 0.0]])
        actual = nnpz.redden_reference(flux, correction, 0.1)
        np.testing.assert_allclose(
            actual,
            [[100 * 10 ** (-0.04), 50 * 10 ** (-0.08)], [100.0, 50.0]],
        )

    def test_fits_target_big_endian_ids_are_supported(self) -> None:
        target = self.root / "target.fits"
        table = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="OBJECT_ID", format="K", array=[100, 200]),
                fits.Column(name="u", format="D", unit="uJy", array=[1.0, 2.0]),
                fits.Column(name="u_ERR", format="D", array=[0.1, 0.1]),
                fits.Column(name="VIS", format="D", unit="uJy", array=[2.0, 1.0]),
                fits.Column(name="VIS_ERR", format="D", unit="uJy", array=[0.1, 0.1]),
            ]
        )
        fits.HDUList([fits.PrimaryHDU(), table]).writeto(target)
        loaded = nnpz.load_target(
            nnpz.TargetConfig(
                catalog=target,
                id_column="OBJECT_ID",
                flux_columns={"u": "u", "VIS": "VIS"},
                error_columns={"u": "u_ERR", "VIS": "VIS_ERR"},
            ),
            ["u", "VIS"],
        )
        np.testing.assert_array_equal(loaded.ids, [100, 200])

    def test_fits_target_rejects_non_ujy_flux(self) -> None:
        target = self.root / "target-mag.fits"
        table = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="OBJECT_ID", format="K", array=[100]),
                fits.Column(name="u", format="D", unit="mag", array=[20.0]),
                fits.Column(name="u_ERR", format="D", unit="mag", array=[0.1]),
                fits.Column(name="VIS", format="D", unit="uJy", array=[2.0]),
                fits.Column(name="VIS_ERR", format="D", unit="uJy", array=[0.1]),
            ]
        )
        fits.HDUList([fits.PrimaryHDU(), table]).writeto(target)
        with self.assertRaisesRegex(ValueError, "uJy"):
            nnpz.load_target(
                nnpz.TargetConfig(
                    catalog=target,
                    id_column="OBJECT_ID",
                    flux_columns={"u": "u", "VIS": "VIS"},
                    error_columns={"u": "u_ERR", "VIS": "VIS_ERR"},
                ),
                ["u", "VIS"],
            )

    def test_reference_layout_aligns_photometry_index_and_pdfs(self) -> None:
        reference = nnpz.load_reference(nnpz.ReferenceConfig(**self.reference))
        np.testing.assert_array_equal(reference.ids, [20, 10])
        np.testing.assert_allclose(reference.flux, [[2.0, 1.0], [1.0, 2.0]])
        np.testing.assert_allclose(reference.weight, [0.5, 2.0])
        assert reference.ebv_correction is not None
        np.testing.assert_allclose(reference.ebv_correction, [[1.0, 1.0], [0.0, 0.0]])
        np.testing.assert_array_equal(reference.pdf.argmax(axis=1), [2, 1])
        np.testing.assert_allclose(reference.grid, self.grid)

    def test_predict_writes_native_posterior_and_provenance(self) -> None:
        target = self.root / "target.parquet"
        pd.DataFrame(
            {
                "object_id": [100, 200, 300, 400],
                "flux_u": [2.0, 2.0, -99.0, -2.0],
                "fluxerr_u": [0.1, np.nan, 0.1, 0.1],
                "flux_vis": [4.0, 4.0, -99.0, -4.0],
                "fluxerr_vis": [0.1, np.nan, 0.1, 0.1],
                "z_true": [1.1, 2.2, 3.3, 4.4],
                "gal_ebv": [0.1, 0.1, 0.1, 0.1],
            }
        ).to_parquet(target, index=False)
        recipe = self.root / "method.yaml"
        recipe.write_text(
            yaml.safe_dump(
                {
                    "reference": self.reference,
                    "algorithm": {"neighbors": 1, "smoothing_sigma": 0.0},
                    "sets": {
                        "sample": {
                            "catalog": str(target),
                            "id_column": "object_id",
                            "flux_columns": {"u": "flux_u", "VIS": "flux_vis"},
                            "error_columns": {"u": "fluxerr_u", "VIS": "fluxerr_vis"},
                            "extra_columns": ["z_true"],
                            "ebv_column": "gal_ebv",
                        }
                    },
                }
            )
        )
        out = self.root / "out"
        path = nnpz.predict(recipe, "sample", out, include_posterior=True)
        frame = pd.read_parquet(path)
        np.testing.assert_array_equal(frame.object_id, [100, 200, 300, 400])
        np.testing.assert_allclose(frame.y_pred[:3], [1.0, np.nan, np.nan])
        self.assertTrue(np.isfinite(frame.y_pred.iloc[3]))
        np.testing.assert_array_equal(frame.phz_flags[:3], [0, 1, 1])
        np.testing.assert_allclose(frame.z_true, [1.1, 2.2, 3.3, 4.4])
        self.assertEqual(frame.neighbor_id.iloc[0].tolist(), [10])
        self.assertTrue(frame.has_prediction.iloc[0])
        self.assertFalse(frame.has_prediction.iloc[1])
        self.assertFalse(frame.has_prediction.iloc[2])
        self.assertTrue(frame.has_prediction.iloc[3])
        self.assertIsNone(frame.posterior_mass.iloc[1])
        self.assertIsNone(frame.posterior_mass.iloc[2])
        metadata = PosteriorMetadata.read(path)
        np.testing.assert_allclose(metadata.posterior_grid, self.grid)
        provenance = pd.read_json(out / "provenance.json", typ="series")
        self.assertEqual(provenance["reference_rows"], 2)
        self.assertEqual(provenance["target_rows"], 4)
        with self.assertRaises(FileExistsError):
            nnpz.predict(recipe, "sample", out)
        with self.assertRaisesRegex(ValueError, "unknown set"):
            nnpz.predict(recipe, "missing", self.root / "other")
        self.assertFalse((self.root / "other").exists())


class NnpzExampleTests(TestCase):
    def test_quickstart_example_is_a_valid_external_method(self) -> None:
        from lib.config import Experiment, load_flow
        from lib.config.experiment import External

        experiment = load_flow(Path("examples/configs/euclid_nnpz.yaml"), check=True)
        self.assertIsInstance(experiment, Experiment)
        assert isinstance(experiment, Experiment)
        method = experiment.methods["nnpz"]
        assert isinstance(method, External)
        self.assertEqual(method.kind, "external")
        self.assertEqual(method.model, "photoz.methods.nnpz:predict")
        self.assertEqual(method.options["set_name"], "QUICKSTART")
        self.assertTrue(method.options["include_posterior"])
        self.assertTrue(method.report_from_predictor)
        self.assertEqual(method.report.id_column, "object_id")
        self.assertEqual(method.report.nominal_coverage, 0.7)
