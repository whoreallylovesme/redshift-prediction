from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class CliTest(unittest.TestCase):
    def test_audit_evaluation_runs_as_standalone_script(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
            result = subprocess.run(
                [sys.executable, str(ROOT / "source" / "audit_evaluation.py"), "--help"],
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--results", result.stdout)

    def test_freeze_works_outside_original_server_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training = root / "elsewhere" / "train_grid_v1"
            candidate = training / "fused_w0.5"
            candidate.mkdir(parents=True)
            (candidate / "model.pkl").write_bytes(b"model")
            (candidate / "calibrator.json").write_text("{}")
            model_sha = hashlib.sha256((candidate / "model.pkl").read_bytes()).hexdigest()
            calibrator_sha = hashlib.sha256(
                (candidate / "calibrator.json").read_bytes()
            ).hexdigest()
            selection = {
                "status": "FS_VALIDATION_SELECTION_FROZEN",
                "selected": "fused_w0.5",
                "selected_model": "fused_w0.5/model.pkl",
                "selected_calibrator": "fused_w0.5/calibrator.json",
                "selected_model_sha256": model_sha,
                "selected_calibrator_sha256": calibrator_sha,
            }
            (training / "selection.json").write_text(json.dumps(selection))
            (training / "complete.json").write_text(
                json.dumps(
                    {
                        "candidates": {
                            "fused_w0.5": {"kind": "fused", "class_weight_exponent": 0.5}
                        }
                    }
                )
            )
            audit = root / "audit.json"
            audit.write_text(
                json.dumps(
                    {
                        "status": "FS_TRAIN_SELECTION_INDEPENDENT_AUDIT_PASS",
                        "selected": "fused_w0.5",
                        "checks": 1,
                    }
                )
            )
            environment = os.environ.copy()
            environment.pop("PYTHONPATH", None)
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "source" / "freeze_model.py"),
                    "--training-dir",
                    str(training),
                    "--audit",
                    str(audit),
                    "--out",
                    str(root / "freeze"),
                ],
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "freeze" / "freeze.json").is_file())


if __name__ == "__main__":
    unittest.main()
