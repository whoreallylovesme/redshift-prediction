from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from teddy_happy_testcase import TeddyHappyTestCase

from lib.config import load_flow
from runtime.pipeline import run_config

SOURCE = Path(__file__).resolve().parents[1] / "python_sh" / "aggregate_teddy_happy_rerun.py"
SPEC = importlib.util.spec_from_file_location("aggregate_teddy_happy_rerun_tested", SOURCE)
assert SPEC is not None and SPEC.loader is not None
aggregate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = aggregate
SPEC.loader.exec_module(aggregate)


def write_panel(root: Path, dataset: str, split: str, n: int = 32) -> None:
    ids = np.arange(1_000_000, 1_000_000 + n, dtype=np.int64)
    truth = np.linspace(0.01, 0.8, n, dtype=np.float64)
    for model_index, model in enumerate(aggregate.MODELS):
        model_ids = np.append(ids, 9_000_000) if model in aggregate.TABULAR_MODELS else ids
        model_truth = np.append(truth, 0.2) if model in aggregate.TABULAR_MODELS else truth
        prediction = model_truth + 0.001 * (model_index + 1)
        if model in aggregate.CLIP_MODELS:
            path = aggregate.prediction_path(root, dataset, model, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                path,
                object_id=model_ids,
                z_spec=model_truth,
                z_pred=prediction,
                crps_log1pz=np.full(n, 0.01 + model_index * 0.001),
            )
        else:
            path = aggregate.prediction_path(root, dataset, model, split)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {"object_id": model_ids.astype(str), "z_spec": model_truth, "z_pred": prediction}
            ).to_parquet(path, index=False)


def write_ml_reference(root: Path, dataset: str, split: str) -> None:
    path = root / dataset.capitalize() / f"{dataset}_{split}"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# id mag_r u-g g-r r-i i-z z_spec feat1 feat2 feat3 feat4 feat5\n"]
    truth = np.linspace(0.01, 0.8, 32)
    for index, object_id in enumerate(range(1_000_000, 1_000_032)):
        lines.append(f"{object_id} 0 0 0 0 0 {truth[index]} 0 0 0 0 0\n")
    lines.append(f"1000000 0 0 0 0 0 {truth[0]} 0 0 0 0 0\n")
    path.write_text("".join(lines), encoding="utf-8")


class TeddyHappyAggregateTests(TeddyHappyTestCase):
    def test_phosphoros_prediction_path(self) -> None:
        root = Path("experiment")
        self.assertEqual(
            aggregate.prediction_path(root, "teddy", "phosphoros", "B"),
            root / "phosphoros" / "teddy" / "B_predictions.parquet",
        )

    def test_metrics_and_independent_replay(self) -> None:
        truth = np.array([0.0, 0.5, 1.0])
        prediction = np.array([0.15, 0.5, 1.3])
        result = aggregate.metrics(truth, prediction)
        replay = aggregate.independent_metrics(truth, prediction)
        self.assertApprox(result, replay)
        assert result["outlier_n"] == 2

    def test_bootstrap_uses_clip_minus_random_direction(self) -> None:
        ids = np.arange(100, dtype=np.int64)
        truth = np.linspace(0.05, 0.7, 100)
        random = aggregate.Predictions(
            ids=ids,
            z_spec=truth,
            z_pred=truth + 0.1,
            crps=np.full(100, 0.2),
            source=Path("random"),
            sha256="a",
        )
        clip = aggregate.Predictions(
            ids=ids,
            z_spec=truth,
            z_pred=truth + 0.02,
            crps=np.full(100, 0.1),
            source=Path("clip"),
            sha256="b",
        )
        result = aggregate.bootstrap_pair(clip, random, draws=40, seed=42, chunk_size=7)
        assert result["delta_nmad"] < 0
        self.assertApprox(result["delta_crps"], -0.1)
        assert result["draws"] == 40

    def test_model_panel_contains_only_benchmark_models(self) -> None:
        expected = (
            aggregate.TABULAR_MODELS
            + ("vit_tiny", "capsnet_6ch")
            + ("tabpfn", "phosphoros")
            + aggregate.CLIP_MODELS
        )
        self.assertEqual(aggregate.MODELS, expected)
        self.assertEqual(aggregate.IMAGE_MODELS, ("vit_tiny", "capsnet_6ch"))
        self.assertEqual(set(aggregate.LABELS), set(expected))

    def test_end_to_end_common_id_aggregation(self) -> None:
        for dataset in ("happy", "teddy"):
            with self.subTest(dataset=dataset):
                root = self.tmp_path / dataset / "root"
                for split in aggregate.SPLITS:
                    write_panel(root, dataset, split)
                output = self.tmp_path / dataset / "output"
                result = aggregate.aggregate(root, dataset, output, draws=20)
                common = pd.read_csv(output / "presentation_metrics.csv")
                per_model = pd.read_csv(output / "per_model_metrics.csv")
                paired = pd.read_csv(output / "clip_paired_bootstrap.csv")
                assert result["status"] == "PASS"
                assert len(common) == 39
                assert len(per_model) == 39
                assert len(paired) == 6
                assert set(common.n) == {32}
                assert set(per_model[per_model.model.isin(aggregate.TABULAR_MODELS)].n) == {33}
                assert (output / "presentation_tables.md").is_file()

    def test_prefect_prepare_action(self) -> None:
        root = self.tmp_path / "root"
        for split in aggregate.SPLITS:
            write_panel(root, "teddy", split)
            write_ml_reference(root, "teddy", split)
        phos_path = aggregate.prediction_path(root, "teddy", "phosphoros", "B")
        phos = pd.read_parquet(phos_path)
        phos.loc[0, "z_spec"] += 0.00151457
        phos.to_parquet(phos_path, index=False)
        self.assertTrue(callable(getattr(aggregate, "prepare", None)))
        self.assertTrue(Path("examples/configs/teddy_happy_aggregate.yaml").is_file())
        environment = {
            "ASTRO_EXPERIMENT_ROOT": str(root),
            "ASTRO_AGGREGATE_ROOT": str(self.tmp_path / "result"),
            "ASTRO_BOOTSTRAP_DRAWS": "20",
            "ASTRO_DATA_ROOT": str(root),
            "DATASET": "teddy",
        }
        with patch.dict(os.environ, environment, clear=False):
            result = run_config(load_flow(Path("examples/configs/teddy_happy_aggregate.yaml")))
        output = self.tmp_path / "result" / "aggregated" / "teddy"
        audit = json.loads((output / "audit.json").read_text())
        self.assertEqual(audit["common_rows"], 39)
        self.assertEqual(audit["bootstrap_draws"], 20)
        self.assertEqual(audit["reference_discrepancies"], 1)
        derived = pd.read_parquet(output / "phosphoros_B_predictions.parquet")
        original = pd.read_parquet(phos_path)
        self.assertTrue(derived.object_id.map(type).eq(str).all())
        np.testing.assert_allclose(derived.z_pred, original.z_pred)
        np.testing.assert_allclose(derived.z_spec_template, original.z_spec)
        self.assertEqual(derived.z_spec.iloc[0], 0.01)
        self.assertEqual(len(pd.read_csv(result / "metrics.csv")), 6)
        self.assertTrue((result / "report.html").is_file())
        report = json.loads((result / "report-data.json").read_text())
        self.assertEqual(
            set(report["metadata"]["preparation"]["aggregate"]),
            {
                str(output / name)
                for name in (
                    "per_model_metrics.csv",
                    "presentation_metrics.csv",
                    "clip_paired_bootstrap.csv",
                    "presentation_tables.md",
                    "audit.json",
                    "reference_discrepancies.csv",
                    *(f"common_ids_{split}.parquet" for split in aggregate.SPLITS),
                    *(f"phosphoros_{split}_predictions.parquet" for split in aggregate.SPLITS),
                )
            },
        )
