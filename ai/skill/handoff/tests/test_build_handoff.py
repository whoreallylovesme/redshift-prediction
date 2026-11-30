import hashlib
import importlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import click

SKILL_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(SKILL_ROOT))
builder = importlib.import_module("build_handoff")


class HandoffBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.evidence = self.project / "reports/result.md"
        self.evidence.parent.mkdir()
        self.evidence.write_text("# Synthetic result\n", encoding="utf-8")
        self.input_path = self.root / "handoff.json"
        self.output_path = self.root / "out/HANDOFF.md"
        self.receipt_path = self.root / "out/SHA256.json"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def manifest(self) -> dict[str, Any]:
        return {
            "title": "Synthetic project handoff",
            "generated_at": "2026-11-30T18:00:00+03:00",
            "audience": "next reviewing agent",
            "purpose": "Verify the current state without repeating expensive work",
            "project_root": str(self.project),
            "summary": ["One verified result", "One remaining limitation"],
            "sections": [
                {"title": "1. Current state", "body": "The synthetic experiment is complete."},
                {"title": "2. Method", "body": "Use the saved prediction, not a new fit."},
            ],
            "artifacts": {
                "result_report": {
                    "path": "reports/result.md",
                    "sha256": hashlib.sha256(self.evidence.read_bytes()).hexdigest(),
                }
            },
            "verification": [
                {"name": "synthetic test", "status": "PASS", "evidence": "2/2 assertions"}
            ],
            "constraints": ["Do not rerun the fit", "Keep the negative result"],
            "next_actions": ["Read HANDOFF.md", "Replay the saved prediction"],
        }

    def write_input(self, manifest: Any) -> None:
        self.input_path.write_text(json.dumps(manifest), encoding="utf-8")

    def build(self) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            builder.build_handoff(self.input_path, self.output_path, self.receipt_path),
        )

    def test_builds_deterministic_handoff_and_verified_receipt(self) -> None:
        self.write_input(self.manifest())
        first = self.build()
        initial_bytes = self.output_path.read_bytes()
        second = self.build()
        self.assertEqual(initial_bytes, self.output_path.read_bytes())
        self.assertEqual(first["status"], "HANDOFF_GENERATED_VERIFIED")
        self.assertEqual(second["status"], "HANDOFF_GENERATED_VERIFIED")
        text = self.output_path.read_text(encoding="utf-8")
        self.assertIn("# Synthetic project handoff", text)
        self.assertIn("## 1. Current state", text)
        self.assertIn("## Artifact index", text)
        self.assertIn("## Verification", text)
        self.assertIn("## Constraints", text)
        self.assertIn("## Next actions", text)
        self.assertIn("reports/result.md", text)
        self.assertEqual(
            first["output"]["sha256"], hashlib.sha256(initial_bytes).hexdigest()
        )

    def test_static_report_is_not_accepted_as_manifest(self) -> None:
        self.input_path.write_text("# A static report, not a handoff manifest\n")
        with self.assertRaisesRegex(builder.HandoffError, "valid JSON object"):
            self.build()
        self.assertFalse(self.output_path.exists())

    def test_rejects_artifact_hash_mismatch_without_output(self) -> None:
        manifest = self.manifest()
        manifest["artifacts"]["result_report"]["sha256"] = "0" * 64
        self.write_input(manifest)
        with self.assertRaisesRegex(builder.HandoffError, "sha256 mismatch"):
            self.build()
        self.assertFalse(self.output_path.exists())
        self.assertFalse(self.receipt_path.exists())

    def test_rejects_artifact_outside_project_root(self) -> None:
        manifest = self.manifest()
        manifest["artifacts"]["result_report"]["path"] = "../outside.md"
        self.write_input(manifest)
        with self.assertRaisesRegex(builder.HandoffError, "outside project root"):
            self.build()
        self.assertFalse(self.output_path.exists())

    def test_unverified_items_are_explicit_in_output_and_receipt(self) -> None:
        manifest = self.manifest()
        manifest["verification"][0]["status"] = "FAIL"
        manifest["verification"][0]["evidence"] = "known baseline failure"
        self.write_input(manifest)
        receipt = self.build()
        self.assertEqual(receipt["status"], "HANDOFF_GENERATED_WITH_UNVERIFIED_ITEMS")
        self.assertIn("**FAIL**", self.output_path.read_text(encoding="utf-8"))

    def test_requires_next_actions(self) -> None:
        manifest = self.manifest()
        del manifest["next_actions"]
        self.write_input(manifest)
        with self.assertRaisesRegex(builder.HandoffError, "next_actions"):
            self.build()
        self.assertFalse(self.output_path.exists())

    def test_main_is_click_command(self) -> None:
        self.assertIsInstance(builder.main, click.Command)

    def test_cli_end_to_end(self) -> None:
        self.write_input(self.manifest())
        subprocess.run(
            [
                sys.executable,
                str(SKILL_ROOT / "build_handoff.py"),
                "--input",
                str(self.input_path),
                "--output",
                str(self.output_path),
                "--receipt",
                str(self.receipt_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertTrue(self.output_path.is_file())
        self.assertTrue(self.receipt_path.is_file())


if __name__ == "__main__":
    unittest.main()
