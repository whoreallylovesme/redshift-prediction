from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

from lib.config import load_flow
from runtime.pipeline import run_config

SOURCE = Path(__file__).resolve().parents[1] / "python_sh" / "fit_teddy_happy_tabpfn.py"
SPEC = importlib.util.spec_from_file_location("fit_teddy_happy_tabpfn_tested", SOURCE)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class FakeTabPFN:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.train_x: np.ndarray | None = None
        self.train_z: np.ndarray | None = None

    def fit(self, train_x: np.ndarray, train_z: np.ndarray) -> None:
        self.train_x = train_x
        self.train_z = train_z

    def predict(self, query: np.ndarray, output_type: str) -> dict[str, np.ndarray]:
        assert output_type == "main"
        return {"median": query[:, 0]}


class TabPFNRunnerTests(unittest.TestCase):
    def write_catalog(self, path: Path, rows: list[tuple[int, float]]) -> None:
        lines = ["# id mag_r u-g g-r r-i i-z z_spec feat1 feat2 feat3 feat4 feat5\n"]
        for object_id, z_spec in rows:
            features = " ".join([str(np.log1p(z_spec))] * 5)
            lines.append(f"{object_id} 1 2 3 4 5 {z_spec} {features}\n")
        path.write_text("".join(lines), encoding="utf-8")

    def test_catalogue_last_row_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "teddy_B"
            self.write_catalog(path, [(10, 0.1), (20, 0.2), (10, 0.3)])
            frame = runner.read_catalog(path)
            self.assertEqual(frame.object_id.tolist(), ["20", "10"])
            self.assertEqual(frame.catalog_row.tolist(), [2, 3])
            self.assertEqual(frame.z_spec.tolist(), [0.2, 0.3])

    def test_fake_fit_preserves_ids_protocol_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "Teddy"
            data.mkdir()
            self.write_catalog(data / "teddy_A", [(1, 0.1), (2, 0.2), (3, 0.3)])
            for split in "BCD":
                self.write_catalog(data / f"teddy_{split}", [(4, 0.4), (5, 0.5)])
            checkpoint = root / "checkpoint.ckpt"
            checkpoint.write_bytes(b"test-checkpoint")
            checkpoint_sha = runner.sha256_file(checkpoint)
            with patch("importlib.metadata.version", return_value="2.0.9"):
                rows = runner.run_tabpfn(
                    dataset="teddy",
                    data_root=root,
                    out_dir=root / "out",
                    gpu_uuid="test",
                    checkpoint=checkpoint,
                    expected_checkpoint_sha=checkpoint_sha,
                    model_factory=FakeTabPFN,
                    require_cuda=False,
                )
            self.assertEqual(len(rows), 3)
            for split in "BCD":
                predictions = pd.read_parquet(root / "out" / f"{split}_predictions.parquet")
                self.assertEqual(predictions.object_id.tolist(), ["4", "5"])
                np.testing.assert_allclose(predictions.z_pred, [0.4, 0.5], rtol=1e-6)
                self.assertEqual(predictions.split.tolist(), [split, split])
            self.assertEqual(
                runner.audit_tabpfn(
                    root / "out", root, "teddy", expected_checkpoint_sha=checkpoint_sha
                ),
                {"status": "PASS", "rows": 3},
            )
            self.assertEqual(rows[0]["outlier_fraction"], 0.0)
            self.assertEqual(rows[0]["nmad"], 0.0)
            runner.prepare(
                dataset="teddy",
                data_root=root,
                out_dir=root / "out",
                gpu_uuid="test",
                checkpoint=checkpoint,
                expected_checkpoint_sha=checkpoint_sha,
                audit_only=True,
            )
            self.assertEqual(
                json.loads((root / "out" / "audit.json").read_text()),
                {"status": "PASS", "rows": 3},
            )

    def test_prefect_preparation_feeds_three_saved_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "Teddy"
            data.mkdir()
            self.write_catalog(data / "teddy_A", [(1, 0.1), (2, 0.2), (3, 0.3)])
            sources = []
            for split in "BCD":
                source = data / f"teddy_{split}"
                self.write_catalog(source, [(4, 0.4), (5, 0.5)])
                sources.append(str(source))
            checkpoint = root / "checkpoint.ckpt"
            checkpoint.write_bytes(b"test-checkpoint")
            checkpoint_sha = runner.sha256_file(checkpoint)
            fit = root / "prepared"
            outputs = [str(fit / f"{split}_predictions.parquet") for split in "BCD"]
            outputs += [
                str(fit / name)
                for name in ("fit_receipt.json", "metrics.csv", "complete.json", "audit.json")
            ]
            report = {
                "id_column": "object_id",
                "truth_column": "z_spec",
                "prediction_column": "z_pred",
                "role": "validation",
            }
            config = {
                "name": "synthetic TabPFN",
                "output": str(root / "pipeline"),
                "task": "photoz.report:PHOTOZ",
                "cache": False,
                "preparation": {
                    "tabpfn": {
                        "action": f"{runner.__name__}:prepare",
                        "params": {
                            "dataset": "teddy",
                            "data_root": str(root),
                            "out_dir": str(fit),
                            "gpu_uuid": "test",
                            "checkpoint": str(checkpoint),
                            "expected_checkpoint_sha": checkpoint_sha,
                            "require_cuda": False,
                        },
                        "inputs": [str(data / "teddy_A"), *sources, str(checkpoint)],
                        "outputs": outputs,
                    }
                },
                "methods": {
                    f"tabpfn_{split}": {
                        "kind": "saved",
                        "predictions": str(fit / f"{split}_predictions.parquet"),
                        "split": split,
                        "report": report,
                    }
                    for split in "BCD"
                },
            }
            flow_path = root / "flow.yaml"
            flow_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            fake = SimpleNamespace(TabPFNRegressor=FakeTabPFN)
            with (
                patch.dict(sys.modules, {"tabpfn": fake}),
                patch("importlib.metadata.version", return_value="2.0.9"),
            ):
                result = run_config(load_flow(flow_path))
            saved = pd.read_csv(result / "metrics.csv")
            self.assertEqual(set(saved["split"]), {"B", "C", "D"})
            self.assertTrue((result / "report.html").is_file())
            report_data = json.loads((result / "report-data.json").read_text())
            fingerprints = report_data["metadata"]["preparation"]["tabpfn"]
            self.assertEqual(set(fingerprints), set(outputs))
            for path, digest in fingerprints.items():
                self.assertEqual(runner.sha256_file(Path(path)), digest)


if __name__ == "__main__":
    unittest.main()
