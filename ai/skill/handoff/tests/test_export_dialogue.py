import hashlib
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

SKILL_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(SKILL_ROOT))
exporter = importlib.import_module("export_dialogue")


class DialogueExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input_path = self.root / "wire.jsonl"
        self.output_path = self.root / "DIALOGUE.jsonl"
        self.receipt_path = self.root / "DIALOGUE_RECEIPT.json"
        records = [
            {"type": "llm.request", "payload": {"bookkeeping": True}},
            {
                "type": "context.append_message",
                "message": {"role": "user", "content": "Use api_key=synthetic-secret-value"},
            },
            {
                "type": "context.append_loop_event",
                "event": {
                    "type": "content.part",
                    "part": {"kind": "text", "text": "Authorization: Bearer abcdef1234567890"},
                },
            },
            {
                "type": "context.append_loop_event",
                "event": {
                    "type": "tool.call",
                    "tool": "demo",
                    "args": {"access_token": "synthetic-token-value", "query": "SELECT 1"},
                },
            },
            {
                "type": "context.append_loop_event",
                "event": {
                    "type": "tool.result",
                    "result": {"safe": True, "text": "prediction complete"},
                },
            },
            {
                "type": "context.apply_compaction",
                "summary": "Synthetic conversation summary",
            },
        ]
        self.input_path.write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.temp.cleanup()

    def export(self) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            exporter.export_dialogue(self.input_path, self.output_path, self.receipt_path),
        )

    def test_exports_conversation_and_redacts_secrets_deterministically(self) -> None:
        first = self.export()
        initial = self.output_path.read_bytes()
        second = self.export()
        self.assertEqual(initial, self.output_path.read_bytes())
        self.assertEqual(first["status"], "DIALOGUE_EXPORTED_WITH_REDACTIONS")
        self.assertEqual(second["status"], "DIALOGUE_EXPORTED_WITH_REDACTIONS")
        text = self.output_path.read_text(encoding="utf-8")
        self.assertNotIn("synthetic-secret-value", text)
        self.assertNotIn("abcdef1234567890", text)
        self.assertNotIn("synthetic-token-value", text)
        self.assertIn("SELECT 1", text)
        self.assertIn("prediction complete", text)
        self.assertIn("Synthetic conversation summary", text)
        self.assertNotIn("bookkeeping", text)
        self.assertGreaterEqual(first["redactions"], 3)
        self.assertEqual(first["included_records"], 5)
        self.assertEqual(first["skipped_records"], 1)
        self.assertEqual(
            first["output"]["sha256"], hashlib.sha256(initial).hexdigest()
        )

    def test_redaction_is_idempotent(self) -> None:
        self.export()
        second_output = self.root / "SECOND.jsonl"
        second_receipt = self.root / "SECOND_RECEIPT.json"
        receipt = exporter.export_dialogue(self.output_path, second_output, second_receipt)
        self.assertEqual(receipt["redactions"], 0)
        self.assertEqual(self.output_path.read_bytes(), second_output.read_bytes())

    def test_invalid_json_line_fails_without_output(self) -> None:
        self.input_path.write_text("{not-json}\n", encoding="utf-8")
        with self.assertRaisesRegex(exporter.DialogueExportError, "line 1"):
            self.export()
        self.assertFalse(self.output_path.exists())


if __name__ == "__main__":
    unittest.main()
