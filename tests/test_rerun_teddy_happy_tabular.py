from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from teddy_happy_testcase import TeddyHappyTestCase

SOURCE = Path(__file__).resolve().parents[1] / "python_sh" / "rerun_teddy_happy_tabular.py"
SPEC = importlib.util.spec_from_file_location("rerun_teddy_happy_tabular_tested", SOURCE)
assert SPEC is not None and SPEC.loader is not None
rerun = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rerun
SPEC.loader.exec_module(rerun)


def write_catalogue(
    path: Path,
    object_ids: list[str],
    z_specs: list[float],
    feature_offset: float = 0.0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (object_id, z_spec) in enumerate(zip(object_ids, z_specs, strict=True)):
        rows.append(
            {
                "object_id": object_id,
                "mag_r": 20.0,
                "u-g": 1.0,
                "g-r": 0.5,
                "r-i": 0.25,
                "i-z": 0.1,
                "z_spec": z_spec,
                **{
                    feature: feature_offset + index + feature_index
                    for feature_index, feature in enumerate(rerun.FEATURES)
                },
            }
        )
    pd.DataFrame(rows, columns=rerun.RAW_COLUMNS).to_csv(
        path, sep=" ", header=False, index=False, float_format="%.17g"
    )


def make_audit_case(data_root: Path, runs_root: Path) -> None:
    for dataset, (folder, prefix) in rerun.DATASETS.items():
        for split in ("A", *rerun.TEST_SPLITS):
            ids = [str(index + 1) for index in range(6)]
            z_specs = [0.125 + 0.125 * index for index in range(6)]
            write_catalogue(data_root / folder / f"{prefix}_{split}", ids, z_specs)
        for model_index, model_name in enumerate(rerun.MODEL_NAMES):
            model_dir = runs_root / dataset / model_name
            model_dir.mkdir(parents=True)
            for split_index, split in enumerate(rerun.TEST_SPLITS):
                z_spec_array = np.array([0.125 + 0.125 * index for index in range(6)])
                predictions = z_spec_array + 0.001 * (model_index + split_index + 1)
                pd.DataFrame(
                    {
                        "object_id": [str(index + 1) for index in range(6)],
                        "catalog_row": np.arange(6, dtype=np.int64),
                        "split": split,
                        "z_spec": z_spec_array,
                        "z_pred": predictions,
                    }
                ).to_parquet(model_dir / f"{split}_predictions.parquet", index=False)


class TabularRerunTests(TeddyHappyTestCase):
    def test_catalogue_last_row_wins_and_preserves_original_row(self) -> None:
        path = self.tmp_path / "teddy_B"
        write_catalogue(path, ["10", "20", "10"], [0.1, 0.2, 0.3], feature_offset=1.0)

        frame = rerun.load_catalogue(path, "B")

        assert frame["object_id"].tolist() == ["20", "10"]
        assert frame["catalog_row"].tolist() == [1, 2]
        assert frame["split"].tolist() == ["B", "B"]
        self.assertApprox(frame["z_spec"].tolist(), [0.2, 0.3])
        assert frame.loc[1, "feat1"] == 3.0

    def test_metrics_use_exact_nmad_factor_and_inclusive_outlier_boundary(self) -> None:
        metrics = rerun.compute_metrics(
            np.zeros(4, dtype=np.float64),
            np.array([0.0, 0.01, -0.01, 0.15], dtype=np.float64),
        )

        assert metrics["n_objects"] == 4
        self.assertApprox(metrics["bias"], 0.005)
        self.assertApprox(metrics["nmad"], 0.014826)
        self.assertApprox(metrics["outlier_fraction"], 0.25)
        self.assertApprox(metrics["outlier_percent"], 25.0)
        assert metrics["n_outliers"] == 1

    def test_estimators_match_frozen_historical_parameters(self) -> None:
        catboost = rerun.make_estimator("catboost").named_steps["model"]
        assert catboost.get_param("iterations") == 500
        assert catboost.get_param("depth") == 12
        assert catboost.get_param("learning_rate") == 0.05
        assert catboost.get_param("l2_leaf_reg") == 1
        assert catboost.get_param("loss_function") == "RMSE"
        assert catboost.get_param("random_seed") == 42
        assert catboost.get_param("thread_count") == 8
        assert catboost.get_param("allow_writing_files") is False

        forest_pipeline = rerun.make_estimator("rf")
        forest = forest_pipeline.named_steps["model"]
        assert forest.get_params() == {
            **forest.get_params(),
            "n_estimators": 500,
            "max_depth": 9,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": 8,
        }
        assert forest_pipeline.named_steps["imputer"].strategy == "median"

        mlp_pipeline = rerun.make_estimator("mlp")
        mlp = mlp_pipeline.named_steps["model"]
        assert mlp.hidden_layer_sizes == (32, 16, 8)
        assert mlp.activation == "relu"
        assert mlp.solver == "adam"
        assert mlp.alpha == 1e-3
        assert mlp.learning_rate_init == 1e-3
        assert mlp.max_iter == 5000
        assert mlp.early_stopping is True
        assert mlp.validation_fraction == 0.1
        assert mlp.n_iter_no_change == 30
        assert mlp.random_state == 42
        assert isinstance(mlp_pipeline.named_steps["scaler"], rerun.StandardScaler)

        llr_pipeline = rerun.make_estimator("llr")
        assert llr_pipeline.named_steps["model"].k == 1200
        assert isinstance(llr_pipeline.named_steps["scaler"], rerun.StandardScaler)

        gam_pipeline = rerun.make_estimator("gam")
        gam = gam_pipeline.named_steps["model"]
        assert gam.n_splines == 20
        assert gam.lam == 1000.0
        assert gam.max_iter == 200
        assert isinstance(gam_pipeline.named_steps["scaler"], rerun.StandardScaler)

    def test_run_dataset_refuses_to_overwrite_existing_scope(self) -> None:
        existing = self.tmp_path / "runs" / "teddy"
        existing.mkdir(parents=True)

        with self.assertRaisesRegex(FileExistsError, expected_regex="Refusing to overwrite"):
            rerun.run_dataset("teddy", self.tmp_path / "catalogues", self.tmp_path / "runs")

    def test_independent_audit_recomputes_all_30_rows_and_common_cohorts(
        self,
    ) -> None:
        data_root = self.tmp_path / "catalogues"
        runs_root = self.tmp_path / "runs"
        make_audit_case(data_root, runs_root)

        rerun.audit_all(data_root, runs_root, self.tmp_path / "audit")

        per_model = pd.read_csv(self.tmp_path / "audit" / "metrics_per_model.csv")
        common = pd.read_csv(self.tmp_path / "audit" / "metrics_common_ids.csv")
        assert len(per_model) == 30
        assert len(common) == 30
        assert per_model["n_objects"].tolist() == [6] * 30
        assert common["n_objects"].tolist() == [6] * 30
        z_specs = np.array([0.125 + 0.125 * index for index in range(6)])
        expected_deltas = np.array(
            [
                [
                    0.001 * (model_index + split_index + 1) / (1.0 + z_specs)
                    for model_index in range(5)
                ]
                for split_index in range(3)
            ]
        ).reshape(15, 6)
        expected_bias = np.median(expected_deltas, axis=1)
        expected_nmad = 1.4826 * np.median(np.abs(expected_deltas - expected_bias[:, None]), axis=1)
        np.testing.assert_allclose(
            per_model["nmad"].to_numpy(),
            np.tile(expected_nmad, 2),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            per_model["bias"].to_numpy(),
            np.tile(expected_bias, 2),
            rtol=0,
            atol=1e-12,
        )
        summary = json.loads((self.tmp_path / "audit" / "audit_summary.json").read_text())
        assert summary["status"] == "PASS"
        assert summary["per_model_rows"] == 30
        assert summary["common_id_rows"] == 30
        assert summary["common_cohorts"]["teddy_B"]["n_objects"] == 6

    def test_independent_audit_rejects_catalogue_identity_mismatch(self) -> None:
        data_root = self.tmp_path / "catalogues"
        runs_root = self.tmp_path / "runs"
        make_audit_case(data_root, runs_root)
        prediction_path = runs_root / "happy" / "gam" / "D_predictions.parquet"
        predictions = pd.read_parquet(prediction_path)
        predictions.loc[0, "catalog_row"] = 99
        predictions.to_parquet(prediction_path, index=False)

        with self.assertRaisesRegex(ValueError, expected_regex="catalog_row mismatch"):
            rerun.audit_all(data_root, runs_root, self.tmp_path / "audit")
