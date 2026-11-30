import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, cast

import click


class HandoffError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HandoffError(f"{name} must be an object")
    return cast(dict[str, Any], value)


def as_list(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise HandoffError(f"{name} must be a non-empty list")
    return cast(list[Any], value)


def as_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HandoffError(f"{name} must be a non-empty string")
    return value


def string_list(value: Any, name: str) -> list[str]:
    return [as_string(item, f"{name}[{index}]") for index, item in enumerate(as_list(value, name))]


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HandoffError("input must be a valid JSON object") from exc
    return as_object(value, "input")


def validate_artifacts(value: Any, project_root: Path) -> dict[str, Any]:
    artifacts = as_object(value, "artifacts")
    if not artifacts:
        raise HandoffError("artifacts must be a non-empty object")
    for name, raw_artifact in artifacts.items():
        artifact = as_object(raw_artifact, f"artifacts.{name}")
        relative = Path(as_string(artifact.get("path"), f"artifacts.{name}.path"))
        if relative.is_absolute() or ".." in relative.parts:
            raise HandoffError(f"artifact {name} is outside project root")
        path = (project_root / relative).resolve()
        if not path.is_relative_to(project_root) or not path.is_file():
            raise HandoffError(f"artifact {name} is outside project root or missing")
        expected = as_string(artifact.get("sha256"), f"artifacts.{name}.sha256")
        actual = sha256_file(path)
        if actual != expected:
            raise HandoffError(f"artifact {name} sha256 mismatch: {actual} != {expected}")
    return artifacts


def validate_verification(value: Any) -> tuple[list[Any], bool]:
    checks = as_list(value, "verification")
    all_passed = True
    for index, raw_check in enumerate(checks):
        check = as_object(raw_check, f"verification[{index}]")
        as_string(check.get("name"), f"verification[{index}].name")
        status = as_string(check.get("status"), f"verification[{index}].status")
        if status not in {"PASS", "FAIL", "BLOCKED", "UNKNOWN"}:
            raise HandoffError(f"unsupported verification status: {status}")
        as_string(check.get("evidence"), f"verification[{index}].evidence")
        all_passed = all_passed and status == "PASS"
    return checks, all_passed


def validate_manifest(
    manifest: dict[str, Any], input_path: Path
) -> tuple[Path, dict[str, Any], bool]:
    required = (
        "title",
        "generated_at",
        "audience",
        "purpose",
        "project_root",
        "summary",
        "sections",
        "artifacts",
        "verification",
        "constraints",
        "next_actions",
    )
    for field in required:
        if field not in manifest:
            raise HandoffError(f"missing required field: {field}")
    for field in ("title", "generated_at", "audience", "purpose", "project_root"):
        as_string(manifest[field], field)
    string_list(manifest["summary"], "summary")
    for index, raw_section in enumerate(as_list(manifest["sections"], "sections")):
        section = as_object(raw_section, f"sections[{index}]")
        as_string(section.get("title"), f"sections[{index}].title")
        as_string(section.get("body"), f"sections[{index}].body")
    string_list(manifest["constraints"], "constraints")
    string_list(manifest["next_actions"], "next_actions")
    raw_root = Path(manifest["project_root"])
    project_root = raw_root if raw_root.is_absolute() else input_path.parent / raw_root
    project_root = project_root.resolve()
    if not project_root.is_dir():
        raise HandoffError("project_root must be an existing directory")
    artifacts = validate_artifacts(manifest["artifacts"], project_root)
    _, all_passed = validate_verification(manifest["verification"])
    return project_root, artifacts, all_passed


def render_handoff(manifest: dict[str, Any], artifacts: dict[str, Any], template: str) -> str:
    summary = "\n".join(f"- {item}" for item in string_list(manifest["summary"], "summary"))
    sections = "\n".join(
        f"## {as_object(section, 'section')['title']}\n\n{as_object(section, 'section')['body']}\n"
        for section in as_list(manifest["sections"], "sections")
    )
    artifact_lines = "\n".join(
        f"- `{name}`: `{artifacts[name]['path']}` — SHA256 `{artifacts[name]['sha256']}`"
        for name in sorted(artifacts)
    )
    verification_lines = "\n".join(
        f"- **{as_object(check, 'check')['status']}** {as_object(check, 'check')['name']} — "
        f"{as_object(check, 'check')['evidence']}"
        for check in as_list(manifest["verification"], "verification")
    )
    constraints = "\n".join(
        f"- {item}" for item in string_list(manifest["constraints"], "constraints")
    )
    next_actions = "\n".join(
        f"{index}. {item}"
        for index, item in enumerate(
            string_list(manifest["next_actions"], "next_actions"), 1
        )
    )
    replacements = {
        "TITLE": as_string(manifest["title"], "title"),
        "GENERATED_AT": as_string(manifest["generated_at"], "generated_at"),
        "AUDIENCE": as_string(manifest["audience"], "audience"),
        "PURPOSE": as_string(manifest["purpose"], "purpose"),
        "PROJECT_ROOT": as_string(manifest["project_root"], "project_root"),
        "SUMMARY": summary,
        "SECTIONS": sections,
        "ARTIFACTS": artifact_lines,
        "VERIFICATION": verification_lines,
        "CONSTRAINTS": constraints,
        "NEXT_ACTIONS": next_actions,
    }
    for key, value in replacements.items():
        template = template.replace(f"{{{{{key}}}}}", value)
    unresolved = re.findall(r"\{\{[A-Z_]+\}\}", template)
    if unresolved:
        raise HandoffError(f"unresolved template placeholders: {unresolved}")
    return template


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = stream.name
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def build_handoff(input_path: Path, output_path: Path, receipt_path: Path) -> dict[str, Any]:
    manifest = load_manifest(input_path)
    _, artifacts, all_passed = validate_manifest(manifest, input_path)
    template_path = Path(__file__).with_name("TEMPLATE.md")
    rendered = render_handoff(manifest, artifacts, template_path.read_text(encoding="utf-8"))
    atomic_write(output_path, rendered)
    status = (
        "HANDOFF_GENERATED_VERIFIED"
        if all_passed
        else "HANDOFF_GENERATED_WITH_UNVERIFIED_ITEMS"
    )
    receipt = {
        "status": status,
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
        },
        "output": {
            "path": str(output_path),
            "bytes": output_path.stat().st_size,
            "sha256": sha256_file(output_path),
        },
        "artifact_map": artifacts,
    }
    atomic_write(receipt_path, json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    return receipt


@click.command(no_args_is_help=True, help="Build a verified HANDOFF.md from a JSON manifest")
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="Input JSON manifest",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output HANDOFF.md",
)
@click.option(
    "--receipt",
    "receipt_path",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Output SHA256 receipt",
)
def main(input_path: Path, output_path: Path, receipt_path: Path) -> None:
    try:
        build_handoff(input_path, output_path, receipt_path)
    except HandoffError as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
