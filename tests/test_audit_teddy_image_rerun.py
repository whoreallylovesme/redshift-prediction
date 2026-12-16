from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from teddy_happy_testcase import TeddyHappyTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python_sh.audit_teddy_image_rerun import MODEL_NAMES, audit_outputs, independent_metrics


class TeddyImageAuditTests(TeddyHappyTestCase):
    def test_independent_metrics_inclusive_outlier_and_centered_nmad(self) -> None:
        result = independent_metrics(np.asarray([0.0, 1.0, 0.5]), np.asarray([0.15, 1.3, 0.5]))
        assert result["n"] == 3
        self.assertApprox(result["bias"], 0.15)
        self.assertApprox(result["nmad"], 0.0)
        assert result["outlier_n"] == 2
        self.assertApprox(result["outlier_pct"], 200 / 3)

    def test_active_models_are_vit_and_capsnet(self) -> None:
        self.assertEqual(MODEL_NAMES, ("vit_tiny", "capsnet6ch"))

    def test_audit_replays_all_six_rows_and_common_ids(self) -> None:
        output_root = self.tmp_path / "outputs"
        data_root = self.tmp_path / "data"
        data_root.mkdir()
        split_ids = {
            split: np.arange(1000 * index, 1000 * index + 5, dtype=np.int64)
            for index, split in enumerate("ABCD")
        }
        for split, ids in split_ids.items():
            metadata = pd.DataFrame(
                {
                    "object_id": ids,
                    "catalog_row": np.arange(5),
                    "split": [split] * 5,
                    "z_spec": np.linspace(0.1, 0.5, 5),
                    "array_index": np.arange(5),
                }
            )
            metadata.to_parquet(data_root / f"teddy_{split}_metadata.parquet", index=False)
            (data_root / f"teddy_{split}_receipt.json").write_text(
                json.dumps({"status": "COMPLETE", "rows": len(ids)})
            )
        for model_index, model in enumerate(MODEL_NAMES):
            run = output_root / model
            (run / "weights").mkdir(parents=True)
            (run / "predictions").mkdir()
            weights = run / "weights/best_model.pt"
            weights.write_bytes(model.encode())
            weight_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
            (run / "fit_summary.json").write_text(
                json.dumps({"status": "FIT_COMPLETE", "train_rows": 4, "validation_rows": 1})
            )
            (run / "run_summary.json").write_text(
                json.dumps({"status": "COMPLETE", "weights": {"sha256": weight_sha}})
            )
            (run / "normalizer.json").write_text(json.dumps({"train_only": True}))
            a_metadata = pd.read_parquet(data_root / "teddy_A_metadata.parquet")
            a_metadata["role"] = ["train"] * 4 + ["validation"]
            a_metadata.to_parquet(run / "A_split_ids.parquet", index=False)
            all_split_ids = [a_metadata]
            metric_rows = []
            for split in "BCD":
                metadata = pd.read_parquet(data_root / f"teddy_{split}_metadata.parquet")
                prediction = metadata.copy()
                prediction["z_pred"] = prediction["z_spec"] + 0.001 * model_index
                prediction.to_parquet(run / f"predictions/teddy_{split}.parquet", index=False)
                metadata["role"] = "evaluation"
                all_split_ids.append(metadata)
                metric_rows.append(
                    {
                        "model": model,
                        "split": split,
                        **independent_metrics(
                            prediction["z_spec"].to_numpy(dtype=np.float32).astype(np.float64),
                            prediction["z_pred"].to_numpy(),
                        ),
                    }
                )
                metric_rows[-1]["nmad_1_4826"] = metric_rows[-1].pop("nmad")
                metric_rows[-1]["outlier_count"] = metric_rows[-1].pop("outlier_n")
                metric_rows[-1]["outlier_percent"] = metric_rows[-1].pop("outlier_pct")
            pd.DataFrame(metric_rows).to_csv(run / "metrics.csv", index=False)
            pd.concat(all_split_ids, ignore_index=True).to_parquet(
                run / "split_ids.parquet", index=False
            )

        audit_dir = self.tmp_path / "audit"
        report = audit_outputs(output_root, data_root, audit_dir)

        assert report["status"] == "PASS"
        assert report["per_model_rows"] == 6
        assert report["common_rows"] == 6
        assert report["max_full_precision_vs_runner_abs_error"] > 0
        assert len(pd.read_csv(audit_dir / "per_model_metrics.csv")) == 6
        common = pd.read_csv(audit_dir / "common_metrics.csv")
        assert len(common) == 6
        assert set(common["n"]) == {5}
