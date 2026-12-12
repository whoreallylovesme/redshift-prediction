from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from source.audit_training import choose_candidate  # noqa: E402
from source.freeze_model import resolve_frozen_paths  # noqa: E402


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SelectionAuditTest(unittest.TestCase):
    def test_independent_choice_uses_ba_nll_and_name(self) -> None:
        records = {
            "b": {"mean_field_balanced_accuracy": 0.8, "nll": 0.4},
            "a": {"mean_field_balanced_accuracy": 0.8, "nll": 0.4},
            "c": {"mean_field_balanced_accuracy": 0.8, "nll": 0.5},
        }
        self.assertEqual(choose_candidate(records), "a")

    def test_frozen_paths_require_matching_audit_and_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "fused_w0.5"
            candidate.mkdir()
            (candidate / "model.pkl").write_bytes(b"model")
            (candidate / "calibrator.json").write_text("{}")
            selection = {
                "status": "FS_VALIDATION_SELECTION_FROZEN",
                "selected": "fused_w0.5",
                "selected_model": "fused_w0.5/model.pkl",
                "selected_calibrator": "fused_w0.5/calibrator.json",
                "selected_model_sha256": file_sha(candidate / "model.pkl"),
                "selected_calibrator_sha256": file_sha(candidate / "calibrator.json"),
            }
            selection_path = root / "selection.json"
            selection_path.write_text(json.dumps(selection))
            audit_path = root / "audit.json"
            audit_path.write_text(
                json.dumps(
                    {
                        "status": "FS_TRAIN_SELECTION_INDEPENDENT_AUDIT_PASS",
                        "selected": "fused_w0.5",
                    }
                )
            )
            model, calibrator, _, _ = resolve_frozen_paths(selection_path, audit_path)
            self.assertEqual(model, (candidate / "model.pkl").resolve())
            self.assertEqual(calibrator, (candidate / "calibrator.json").resolve())
            (candidate / "model.pkl").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA"):
                resolve_frozen_paths(selection_path, audit_path)


if __name__ == "__main__":
    unittest.main()
