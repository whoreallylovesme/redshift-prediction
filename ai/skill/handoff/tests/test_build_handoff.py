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
        self.dialogue_path = self.project / "dialogue.jsonl"
        self.dialogue_path.write_text(
            json.dumps({"role": "user", "text": "synthetic dialogue"}) + "\n",
            encoding="utf-8",
        )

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
                },
                "dialogue_dump": {
                    "path": "dialogue.jsonl",
                    "sha256": hashlib.sha256(self.dialogue_path.read_bytes()).hexdigest(),
                },
            },
            "experiments": [
                {
                    "name": "saved synthetic fit",
                    "status": "COMPLETE",
                    "run_path": "runs/synthetic",
                    "recipe": "saved fixed recipe",
                    "result": "negative result retained",
                    "reuse": "use saved predictions",
                    "do_not_repeat": True,
                    "evidence": ["result_report"],
                }
            ],
            "data_assets": [
                {
                    "name": "synthetic table",
                    "status": "VERIFIED",
                    "location": "server-only",
                    "coverage": "four synthetic rows",
                    "notes": "no calibrated images",
                    "evidence": ["result_report"],
                }
            ],
            "source_map": [
                {
                    "path": "reports/result.md",
                    "role": "saved evidence source",
                    "location": "project",
                    "sha256": hashlib.sha256(self.evidence.read_bytes()).hexdigest(),
                }
            ],
            "operations": {
                "active_background_tasks": 0,
                "own_workers": [],
                "server_paths": ["/srv/synthetic"],
                "pending": ["None"],
                "notes": ["large predictions remain server-only"],
            },
            "chronology": [
                {
                    "date": "2026-11-30",
                    "event": "saved prediction audited",
                    "evidence": ["result_report"],
                }
            ],
            "dialogue": {
                "artifact": "dialogue_dump",
                "events": 1,
                "redactions": 0,
                "coverage": "complete sanitized synthetic conversation",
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

    def test_full_registries_and_dialogue_are_rendered(self) -> None:
        self.write_input(self.manifest())
        self.build()
        text = self.output_path.read_text(encoding="utf-8")
        for heading in (
            "## Experiment registry",
            "## Data assets",
            "## Source map",
            "## Operational state",
            "## Chronology",
            "## Dialogue archive",
        ):
            self.assertIn(heading, text)
        self.assertIn("saved synthetic fit", text)
        self.assertIn("do_not_repeat=true", text)
        self.assertIn("dialogue.jsonl", text)

    def test_requires_experiment_registry(self) -> None:
        manifest = self.manifest()
        del manifest["experiments"]
        self.write_input(manifest)
        with self.assertRaisesRegex(builder.HandoffError, "experiments"):
            self.build()

    def test_requires_dialogue_archive(self) -> None:
        manifest = self.manifest()
        del manifest["dialogue"]
        self.write_input(manifest)
        with self.assertRaisesRegex(builder.HandoffError, "dialogue"):
            self.build()

    def test_experiment_evidence_must_reference_declared_artifact(self) -> None:
        manifest = self.manifest()
        manifest["experiments"][0]["evidence"] = ["missing_artifact"]
        self.write_input(manifest)
        with self.assertRaisesRegex(builder.HandoffError, "missing_artifact"):
            self.build()

    def test_failed_experiment_must_be_marked_do_not_repeat(self) -> None:
        manifest = self.manifest()
        manifest["experiments"][0]["status"] = "FAILED"
        manifest["experiments"][0]["do_not_repeat"] = False
        self.write_input(manifest)
        with self.assertRaisesRegex(builder.HandoffError, "do_not_repeat"):
            self.build()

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
