from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import yaml


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _closed_run(run_dir: Path) -> tuple[bool, str]:
    fit_path = run_dir / "fit_summary.json"
    summary_path = run_dir / "run_summary.json"
    if not fit_path.is_file() or not summary_path.is_file():
        return False, "missing fit_summary.json or run_summary.json"
    fit = cast(dict[str, Any], json.loads(fit_path.read_text()))
    summary = cast(dict[str, Any], json.loads(summary_path.read_text()))
    if fit.get("status") != "FIT_COMPLETE" or summary.get("status") != "COMPLETE":
        return False, "fit or run summary is not complete"
    missing = [
        f"teddy_{split}.parquet"
        for split in "BCD"
        if not (run_dir / "predictions" / f"teddy_{split}.parquet").is_file()
    ]
    if missing:
        return False, f"missing predictions: {missing}"
    return True, ""


def run_owner(
    runner: Path,
    configs: list[Path],
    receipt_root: Path,
    log_root: Path,
    attempt: str,
    minimum_free_bytes: int,
) -> int:
    runner = runner.resolve()
    configs = [config.resolve() for config in configs]
    receipt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    owner_pid = os.getpid()
    owner_start_path = receipt_root / f"{attempt}_owner_start.json"
    _write_json(
        owner_start_path,
        {
            "status": "RUNNING",
            "attempt": attempt,
            "owner_pid": owner_pid,
            "started_at": _timestamp(),
            "runner": {"path": str(runner), "sha256": _sha256(runner)},
            "configs": [{"path": str(config), "sha256": _sha256(config)} for config in configs],
            "environment": {
                key: os.environ.get(key)
                for key in (
                    "CUDA_VISIBLE_DEVICES",
                    "PYTHONPATH",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
            "free_bytes": shutil.disk_usage(receipt_root).free,
        },
    )
    completed_models: list[str] = []
    failed_model: str | None = None
    owner_exit = 0
    for config in configs:
        raw = cast(dict[str, Any], yaml.safe_load(config.read_text()))
        model = str(raw["model"])
        run_dir = Path(raw["output_root"]) / model
        child_terminal_path = receipt_root / f"{attempt}_{model}_child_terminal.json"
        child_start_path = receipt_root / f"{attempt}_{model}_child_start.json"
        log_path = log_root / f"{attempt}_{model}.log"
        if run_dir.exists():
            owner_exit = 1
            failed_model = model
            _write_json(
                child_terminal_path,
                {
                    "status": "FAILED",
                    "attempt": attempt,
                    "model": model,
                    "owner_pid": owner_pid,
                    "child_pid": None,
                    "exit_code": None,
                    "finished_at": _timestamp(),
                    "error": f"refusing existing run directory: {run_dir}",
                },
            )
            break
        free_bytes_path = run_dir.parent
        free_bytes_path.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(free_bytes_path).free
        if free_bytes < minimum_free_bytes:
            owner_exit = 1
            failed_model = model
            _write_json(
                child_terminal_path,
                {
                    "status": "FAILED",
                    "attempt": attempt,
                    "model": model,
                    "owner_pid": owner_pid,
                    "child_pid": None,
                    "exit_code": None,
                    "finished_at": _timestamp(),
                    "error": "disk admission failed",
                    "free_bytes": free_bytes,
                    "minimum_free_bytes": minimum_free_bytes,
                },
            )
            break
        command = [sys.executable, str(runner), "run", "--config", str(config)]
        environment = os.environ.copy()
        source_root = str(runner.parent.parent)
        environment["PYTHONPATH"] = os.pathsep.join(
            value for value in (source_root, environment.get("PYTHONPATH")) if value
        )
        started = time.monotonic()
        with log_path.open("x") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, env=environment
            )
            _write_json(
                child_start_path,
                {
                    "status": "RUNNING",
                    "attempt": attempt,
                    "model": model,
                    "owner_pid": owner_pid,
                    "child_pid": process.pid,
                    "command": command,
                    "config_sha256": _sha256(config),
                    "log": str(log_path),
                    "run_dir": str(run_dir),
                    "started_at": _timestamp(),
                    "free_bytes": free_bytes,
                },
            )
            return_code = process.wait()
        closed, closure_error = _closed_run(run_dir) if return_code == 0 else (False, "")
        status = "COMPLETE" if closed else "FAILED"
        _write_json(
            child_terminal_path,
            {
                "status": status,
                "attempt": attempt,
                "model": model,
                "owner_pid": owner_pid,
                "child_pid": process.pid,
                "exit_code": return_code,
                "finished_at": _timestamp(),
                "elapsed_seconds": time.monotonic() - started,
                "run_dir": str(run_dir),
                "closure_error": closure_error,
                "free_bytes": shutil.disk_usage(receipt_root).free,
            },
        )
        if not closed:
            failed_model = model
            owner_exit = return_code if return_code != 0 else 1
            break
        completed_models.append(model)
    _write_json(
        receipt_root / f"{attempt}_owner_terminal.json",
        {
            "status": "COMPLETE" if owner_exit == 0 else "FAILED",
            "attempt": attempt,
            "owner_pid": owner_pid,
            "exit_code": owner_exit,
            "finished_at": _timestamp(),
            "completed_models": completed_models,
            "failed_model": failed_model,
            "free_bytes": shutil.disk_usage(receipt_root).free,
        },
    )
    return owner_exit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--config", action="append", required=True, type=Path)
    parser.add_argument("--receipt-root", required=True, type=Path)
    parser.add_argument("--log-root", required=True, type=Path)
    parser.add_argument("--attempt", required=True)
    parser.add_argument("--min-free-gib", type=float, default=20.0)
    args = parser.parse_args()
    if args.min_free_gib < 20:
        raise ValueError("The free-disk reserve must be at least 20 GiB")
    exit_code = run_owner(
        args.runner,
        args.config,
        args.receipt_root,
        args.log_root,
        args.attempt,
        int(args.min_free_gib * 1024**3),
    )
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
