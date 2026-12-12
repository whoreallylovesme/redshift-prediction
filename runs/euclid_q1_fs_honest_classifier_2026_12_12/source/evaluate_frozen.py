from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.evaluation import paired_bootstrap, reliability_bins  # noqa: E402
from source.prediction import validate_closure_documents  # noqa: E402
from source.training import classification_metrics  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-audit", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    closure = json.loads((args.predictions.parent / "complete.json").read_text())
    audit = json.loads(args.prediction_audit.read_text())
    freeze = json.loads((args.freeze_dir / "freeze.json").read_text())
    validate_closure_documents(closure, audit, freeze)
    if closure["predictions_sha256"] != sha256(args.predictions):
        raise ValueError("prediction SHA differs from closure")
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.predictions, allow_pickle=False) as saved:
        ids = saved["object_id"].astype(np.int64)
        raw = saved["raw_probabilities"].astype(np.float64)
        probabilities = saved["probabilities"].astype(np.float64)
    reference = pd.read_parquet(args.cohort_dir / "test.parquet")
    if not np.array_equal(reference.object_id.to_numpy(np.int64), ids):
        raise ValueError("test reference and prediction IDs differ")
    labels = reference.target.to_numpy(np.int64)
    components = reference.component.to_numpy(np.int64)
    groups = {
        "pooled": np.ones(len(reference), dtype=bool),
        "F": reference.field.eq("F").to_numpy(),
        "S": reference.field.eq("S").to_numpy(),
    }
    for source in sorted(reference.source.unique()):
        groups[f"source:{source}"] = reference.source.eq(source).to_numpy()
    metrics = {
        name: {
            "calibrated": classification_metrics(probabilities[selected], labels[selected]),
            "raw": classification_metrics(raw[selected], labels[selected]),
        }
        for name, selected in groups.items()
        if selected.any()
    }
    result = {
        "status": "FS_TEST_EVALUATION_COMPLETE",
        "role": "test",
        "objects": len(reference),
        "metrics": metrics,
        "mean_field_balanced_accuracy": float(
            np.mean(
                [
                    metrics["F"]["calibrated"]["balanced_accuracy"],
                    metrics["S"]["calibrated"]["balanced_accuracy"],
                ]
            )
        ),
        "paired_calibrated_minus_raw": paired_bootstrap(
            probabilities,
            raw,
            labels,
            components,
            draws=args.draws,
            seed=20261212,
        ),
        "reliability": reliability_bins(probabilities, labels),
        "prediction_audit_sha256": sha256(args.prediction_audit),
        "predictions_sha256": sha256(args.predictions),
        "model_sha256": freeze["model_sha256"],
        "calibrator_sha256": freeze["calibrator_sha256"],
        "test_target_read": True,
        "model_selection_performed": False,
        "threshold_selection_performed": False,
        "N_files_read": False,
        "N_rows_read": False,
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=1) + "\n")
    (args.out / "complete.json").write_text(
        json.dumps({"metrics.json": sha256(args.out / "metrics.json")}, indent=1) + "\n"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "objects": len(reference),
                "mean_field_BA": result["mean_field_balanced_accuracy"],
                "QSO": result["metrics"]["pooled"]["calibrated"]["per_class"][2],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
