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
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def as_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise HandoffError(f"{name} must be a non-negative integer")
    return cast(int, value)


def validate_evidence(
    value: Any, artifacts: dict[str, Any], name: str, allow_empty: bool
) -> list[str]:
    if not isinstance(value, list) or (not value and not allow_empty):
        raise HandoffError(f"{name} must be a non-empty evidence list")
    evidence = [as_string(item, f"{name}[{index}]") for index, item in enumerate(value)]
    for artifact in evidence:
        if artifact not in artifacts:
            raise HandoffError(f"{name} references unknown artifact {artifact}")
    return evidence


def validate_experiments(value: Any, artifacts: dict[str, Any]) -> list[Any]:
    experiments = as_list(value, "experiments")
    closed = {"COMPLETE", "PARTIAL", "FAILED", "NEGATIVE"}
    allowed = closed | {"READY", "PENDING", "NOT_RUN"}
    for index, raw_experiment in enumerate(experiments):
        name = f"experiments[{index}]"
        experiment = as_object(raw_experiment, name)
        experiment_name = as_string(experiment.get("name"), f"{name}.name")
        status = as_string(experiment.get("status"), f"{name}.status")
        if status not in allowed:
            raise HandoffError(f"unsupported experiment status: {status}")
        for field in ("run_path", "recipe", "result", "reuse"):
            as_string(experiment.get(field), f"{name}.{field}")
        do_not_repeat = experiment.get("do_not_repeat")
        if not isinstance(do_not_repeat, bool):
            raise HandoffError(f"{name}.do_not_repeat must be boolean")
        if status in closed and not do_not_repeat:
            raise HandoffError(f"{experiment_name}: closed experiment requires do_not_repeat=true")
        evidence = validate_evidence(
            experiment.get("evidence"),
            artifacts,
            f"{name}.evidence",
            status in {"PENDING", "NOT_RUN"},
        )
        if status in closed and not evidence:
            raise HandoffError(f"{experiment_name}: closed experiment requires evidence")
    return experiments


def validate_data_assets(value: Any, artifacts: dict[str, Any]) -> list[Any]:
    assets = as_list(value, "data_assets")
    for index, raw_asset in enumerate(assets):
        name = f"data_assets[{index}]"
        asset = as_object(raw_asset, name)
        for field in ("name", "status", "location", "coverage", "notes"):
            as_string(asset.get(field), f"{name}.{field}")
        validate_evidence(asset.get("evidence"), artifacts, f"{name}.evidence", False)
    return assets


def validate_source_map(value: Any, project_root: Path) -> list[Any]:
    sources = as_list(value, "source_map")
    for index, raw_source in enumerate(sources):
        name = f"source_map[{index}]"
        source = as_object(raw_source, name)
        path_value = as_string(source.get("path"), f"{name}.path")
        as_string(source.get("role"), f"{name}.role")
        location = as_string(source.get("location"), f"{name}.location")
        if location == "server":
            continue
        relative = Path(path_value)
        if relative.is_absolute() or ".." in relative.parts:
            raise HandoffError(f"{name} is outside project root")
        path = (project_root / relative).resolve()
        if not path.is_relative_to(project_root) or not path.is_file():
            raise HandoffError(f"{name} is outside project root or missing")
        expected = as_string(source.get("sha256"), f"{name}.sha256")
        actual = sha256_file(path)
        if actual != expected:
            raise HandoffError(f"{name} sha256 mismatch: {actual} != {expected}")
    return sources


def validate_operations(value: Any) -> dict[str, Any]:
    operations = as_object(value, "operations")
    as_nonnegative_int(
        operations.get("active_background_tasks"), "operations.active_background_tasks"
    )
    workers = operations.get("own_workers")
    if not isinstance(workers, list):
        raise HandoffError("operations.own_workers must be a list")
    for index, worker in enumerate(workers):
        as_string(worker, f"operations.own_workers[{index}]")
    for field in ("server_paths", "pending", "notes"):
        string_list(operations.get(field), f"operations.{field}")
    return operations


def validate_chronology(value: Any, artifacts: dict[str, Any]) -> list[Any]:
    events = as_list(value, "chronology")
    for index, raw_event in enumerate(events):
        name = f"chronology[{index}]"
        event = as_object(raw_event, name)
        as_string(event.get("date"), f"{name}.date")
        as_string(event.get("event"), f"{name}.event")
        validate_evidence(event.get("evidence"), artifacts, f"{name}.evidence", False)
    return events


def validate_dialogue(value: Any, artifacts: dict[str, Any]) -> dict[str, Any]:
    dialogue = as_object(value, "dialogue")
    artifact = as_string(dialogue.get("artifact"), "dialogue.artifact")
    if artifact not in artifacts:
        raise HandoffError(f"dialogue references unknown artifact {artifact}")
    as_nonnegative_int(dialogue.get("events"), "dialogue.events")
    as_nonnegative_int(dialogue.get("redactions"), "dialogue.redactions")
    as_string(dialogue.get("coverage"), "dialogue.coverage")
    return dialogue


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
        "experiments",
        "data_assets",
        "source_map",
        "operations",
        "chronology",
        "dialogue",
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
    validate_experiments(manifest["experiments"], artifacts)
    validate_data_assets(manifest["data_assets"], artifacts)
    validate_source_map(manifest["source_map"], project_root)
    validate_operations(manifest["operations"])
    validate_chronology(manifest["chronology"], artifacts)
    validate_dialogue(manifest["dialogue"], artifacts)
    _, all_passed = validate_verification(manifest["verification"])
    return project_root, artifacts, all_passed


def render_experiments(manifest: dict[str, Any]) -> str:
    blocks = []
    for index, raw_experiment in enumerate(as_list(manifest["experiments"], "experiments")):
        experiment = as_object(raw_experiment, f"experiments[{index}]")
        evidence = ", ".join(f"`{item}`" for item in experiment["evidence"])
        blocks.append(
            f"### {experiment['name']}\n\n"
            f"- status: **{experiment['status']}**\n"
            f"- run: `{experiment['run_path']}`\n"
            f"- recipe: {experiment['recipe']}\n"
            f"- result: {experiment['result']}\n"
            f"- reuse: {experiment['reuse']}\n"
            f"- do_not_repeat={str(experiment['do_not_repeat']).lower()}\n"
            f"- evidence: {evidence}"
        )
    return "\n\n".join(blocks)


def render_data_assets(manifest: dict[str, Any]) -> str:
    blocks = []
    for index, raw_asset in enumerate(as_list(manifest["data_assets"], "data_assets")):
        asset = as_object(raw_asset, f"data_assets[{index}]")
        evidence = ", ".join(f"`{item}`" for item in asset["evidence"])
        blocks.append(
            f"### {asset['name']}\n\n"
            f"- status: **{asset['status']}**\n"
            f"- location: `{asset['location']}`\n"
            f"- coverage: {asset['coverage']}\n"
            f"- notes: {asset['notes']}\n"
            f"- evidence: {evidence}"
        )
    return "\n\n".join(blocks)


def render_source_map(manifest: dict[str, Any]) -> str:
    lines = []
    for index, raw_source in enumerate(as_list(manifest["source_map"], "source_map")):
        source = as_object(raw_source, f"source_map[{index}]")
        sha = source.get("sha256", "not locally replayed")
        lines.append(
            f"- `{source['path']}` — {source['role']}; location=`{source['location']}`; "
            f"SHA256 `{sha}`"
        )
    return "\n".join(lines)


def render_operations(manifest: dict[str, Any]) -> str:
    serialized = json.dumps(manifest["operations"], ensure_ascii=False, indent=2, sort_keys=True)
    return f"```json\n{serialized}\n```"


def render_chronology(manifest: dict[str, Any]) -> str:
    lines = []
    for index, raw_event in enumerate(as_list(manifest["chronology"], "chronology")):
        event = as_object(raw_event, f"chronology[{index}]")
        evidence = ", ".join(f"`{item}`" for item in event["evidence"])
        lines.append(f"- **{event['date']}** — {event['event']} Evidence: {evidence}")
    return "\n".join(lines)


def render_dialogue(manifest: dict[str, Any], artifacts: dict[str, Any]) -> str:
    dialogue = as_object(manifest["dialogue"], "dialogue")
    artifact = artifacts[dialogue["artifact"]]
    return (
        f"- artifact: `{dialogue['artifact']}`\n"
        f"- path: `{artifact['path']}`\n"
        f"- SHA256: `{artifact['sha256']}`\n"
        f"- events/records: {dialogue['events']}\n"
        f"- redactions: {dialogue['redactions']}\n"
        f"- coverage: {dialogue['coverage']}"
    )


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
        "EXPERIMENTS": render_experiments(manifest),
        "DATA_ASSETS": render_data_assets(manifest),
        "SOURCE_MAP": render_source_map(manifest),
        "OPERATIONS": render_operations(manifest),
        "CHRONOLOGY": render_chronology(manifest),
        "DIALOGUE": render_dialogue(manifest, artifacts),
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
        "dialogue": manifest["dialogue"],
        "counts": {
            "experiments": len(manifest["experiments"]),
            "data_assets": len(manifest["data_assets"]),
            "source_map": len(manifest["source_map"]),
            "chronology": len(manifest["chronology"]),
        },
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
