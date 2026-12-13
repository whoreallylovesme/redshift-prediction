import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import click
from build_handoff import HandoffError, atomic_write, sha256_file


class DialogueExportError(ValueError):
    pass


SENSITIVE_KEYS = {
    "access_token",
    "api_key",
    "apikey",
    "auth_token",
    "authorization",
    "client_secret",
    "credentials",
    "oauth_token",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "ssh_private_key",
    "token",
}
PRIVATE_KEY_PATTERN = re.compile(
    r"-----BEGIN [^-]+-----.*?-----END [^-]+-----", re.DOTALL
)
BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
ASSIGNMENT_PATTERN = re.compile(
    r"(?i)\b(access_token|refresh_token|api_key|apikey|client_secret|password|oauth_token)"
    r"(\s*[=:]\s*)([\"']?)(?!\[REDACTED_SECRET\])([^\s,\"'}]+)"
)
INCLUDED_TYPES = {
    "context.append_message",
    "context.append_loop_event",
    "context.apply_compaction",
    "context.clear",
    "context.undo",
}


def redact_text(value: str) -> tuple[str, int]:
    value, private_keys = PRIVATE_KEY_PATTERN.subn("[REDACTED_PRIVATE_KEY]", value)
    value, bearers = BEARER_PATTERN.subn("Bearer [REDACTED_SECRET]", value)
    value, assignments = ASSIGNMENT_PATTERN.subn(
        lambda match: f"{match.group(1)}{match.group(2)}{match.group(3)}[REDACTED_SECRET]",
        value,
    )
    return value, private_keys + bearers + assignments


def redact(value: Any, key: str | None = None) -> tuple[Any, int]:
    if isinstance(value, str) and value in {"[REDACTED_SECRET]", "[REDACTED_PRIVATE_KEY]"}:
        return value, 0
    if key is not None and key.lower() in SENSITIVE_KEYS:
        return "[REDACTED_SECRET]", 1
    if isinstance(value, dict):
        result_dict: dict[Any, Any] = {}
        redactions = 0
        for child_key, child_value in value.items():
            redacted, count = redact(child_value, str(child_key))
            result_dict[child_key] = redacted
            redactions += count
        return result_dict, redactions
    if isinstance(value, list):
        result_list: list[Any] = []
        redactions = 0
        for item in value:
            redacted, count = redact(item)
            result_list.append(redacted)
            redactions += count
        return result_list, redactions
    if isinstance(value, str):
        return redact_text(value)
    return value, 0


def export_dialogue(input_path: Path, output_path: Path, receipt_path: Path) -> dict[str, Any]:
    included = 0
    skipped = 0
    redactions = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with (
            input_path.open(encoding="utf-8") as source,
            tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output_path.parent, delete=False
            ) as target,
        ):
            temporary = target.name
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DialogueExportError(f"invalid JSON at line {line_number}") from exc
                if not isinstance(record, dict):
                    raise DialogueExportError(f"line {line_number} must be a JSON object")
                if record.get("type") not in INCLUDED_TYPES:
                    skipped += 1
                    continue
                redacted, count = redact(record)
                redactions += count
                target.write(json.dumps(redacted, ensure_ascii=False) + "\n")
                included += 1
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, output_path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    status = (
        "DIALOGUE_EXPORTED_WITH_REDACTIONS"
        if redactions
        else "DIALOGUE_EXPORTED_NO_SECRETS_DETECTED"
    )
    receipt = {
        "status": status,
        "format": "sanitized-wire-jsonl-v1",
        "source": {"path": str(input_path), "sha256": sha256_file(input_path)},
        "output": {
            "path": str(output_path),
            "bytes": output_path.stat().st_size,
            "sha256": sha256_file(output_path),
        },
        "included_records": included,
        "skipped_records": skipped,
        "redactions": redactions,
        "coverage": sorted(INCLUDED_TYPES),
    }
    atomic_write(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    return receipt


@click.command(no_args_is_help=True, help="Export a sanitized full dialogue from wire.jsonl")
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
)
@click.option(
    "--receipt",
    "receipt_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
)
def main(input_path: Path, output_path: Path, receipt_path: Path) -> None:
    try:
        export_dialogue(input_path, output_path, receipt_path)
    except (DialogueExportError, HandoffError) as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
