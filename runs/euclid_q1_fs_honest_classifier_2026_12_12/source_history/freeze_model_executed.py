from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_frozen_paths(
    selection_path: Path, audit_path: Path
) -> tuple[Path, Path, dict[str, object], dict[str, object]]:
    selection = json.loads(selection_path.read_text())
    audit = json.loads(audit_path.read_text())
    if (
        selection.get("status") != "FS_VALIDATION_SELECTION_FROZEN"
        or audit.get("status") != "FS_TRAIN_SELECTION_INDEPENDENT_AUDIT_PASS"
        or selection.get("selected") != audit.get("selected")
    ):
        raise ValueError("selection and independent audit do not define one frozen candidate")
    root = selection_path.parent.resolve()
    model = (root / str(selection["selected_model"])).resolve()
    calibrator = (root / str(selection["selected_calibrator"])).resolve()
    if not model.is_relative_to(root) or not calibrator.is_relative_to(root):
        raise ValueError("frozen paths escape training directory")
    if selection["selected_model_sha256"] != sha256(model):
        raise ValueError("selected model SHA mismatch")
    if selection["selected_calibrator_sha256"] != sha256(calibrator):
        raise ValueError("selected calibrator SHA mismatch")
    return model, calibrator, selection, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model, calibrator, selection, audit = resolve_frozen_paths(
        args.training_dir / "selection.json", args.audit
    )
    shutil.copyfile(model, args.out / "model.pkl")
    shutil.copyfile(calibrator, args.out / "calibrator.json")
    training = json.loads((args.training_dir / "complete.json").read_text())
    candidate = training["candidates"][selection["selected"]]
    freeze = {
        "status": "FS_MODEL_CALIBRATOR_FROZEN_BEFORE_TEST_AND_N",
        "selected": selection["selected"],
        "kind": candidate["kind"],
        "class_weight_exponent": candidate["class_weight_exponent"],
        "feature_dimensions": {"pixel": 84, "pfinal": 514, "fused": 598},
        "model_sha256": sha256(args.out / "model.pkl"),
        "calibrator_sha256": sha256(args.out / "calibrator.json"),
        "selection_sha256": sha256(args.training_dir / "selection.json"),
        "training_complete_sha256": sha256(args.training_dir / "complete.json"),
        "training_audit_sha256": sha256(args.audit),
        "training_audit_checks": audit["checks"],
        "source_sha256": {
            "train_grid.py": sha256(args.training_dir.parent / "source" / "train_grid.py"),
            "training.py": sha256(args.training_dir.parent / "source" / "training.py"),
            "freeze_model.py": sha256(Path(__file__)),
        },
        "test_target_read": False,
        "test_predictions_written": False,
        "N_files_read": False,
        "N_rows_read": False,
        "N_inference_started": False,
    }
    (args.out / "freeze.json").write_text(json.dumps(freeze, indent=1) + "\n")
    print(json.dumps(freeze), flush=True)


if __name__ == "__main__":
    main()
