from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from teddy_happy_testcase import TeddyHappyTestCase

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
                assert len(common) == 45
                assert len(per_model) == 45
                assert len(paired) == 6
                assert set(common.n) == {32}
                assert set(per_model[per_model.model.isin(aggregate.TABULAR_MODELS)].n) == {33}
                assert (output / "presentation_tables.md").is_file()
