from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.baselines import bit_metrics, normalize_probabilities  # noqa: E402
from source.evaluation import paired_bootstrap  # noqa: E402
from source.n_inference import validate_n_evaluation_gate  # noqa: E402
from source.training import classification_metrics  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--phz", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-audit", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    started = time.monotonic()
    closure = json.loads((args.predictions.parent / "complete.json").read_text())
    prediction_audit = json.loads(args.prediction_audit.read_text())
    freeze = json.loads((args.freeze_dir / "freeze.json").read_text())
    validate_n_evaluation_gate(closure, prediction_audit, freeze)
    if closure["predictions_sha256"] != sha256(args.predictions):
        raise ValueError("N prediction SHA differs from closure")
    args.out.mkdir(parents=True, exist_ok=False)
    with np.load(args.predictions, allow_pickle=False) as saved:
        ours_frame = pd.DataFrame(
            {
                "object_id": saved["object_id"],
                **{f"ours_{index}": saved["probabilities"][:, index] for index in range(3)},
                **{f"raw_{index}": saved["raw_probabilities"][:, index] for index in range(3)},
            }
        )
    reference = pd.read_parquet(args.reference).drop(
        columns=["phz_classification"], errors="ignore"
    )
    phz = pd.read_parquet(args.phz)
    if reference.object_id.duplicated().any() or phz.object_id.duplicated().any():
        raise ValueError("duplicate reference or PHZ object_id")
    data = reference.merge(ours_frame, on="object_id", how="left", validate="one_to_one")
    data = data.merge(phz, on="object_id", how="left", validate="one_to_one")
    labels = data.target.to_numpy(np.int64)
    owners = data.owner_tile.to_numpy(np.int64)
    ours, ours_valid = normalize_probabilities(data[["ours_0", "ours_1", "ours_2"]].to_numpy(float))
    raw, raw_valid = normalize_probabilities(data[["raw_0", "raw_1", "raw_2"]].to_numpy(float))
    phz_probabilities, phz_valid = normalize_probabilities(
        data[["phz_star_prob", "phz_gal_prob", "phz_qso_prob"]].to_numpy(float)
    )
    spe_probabilities, spe_valid = normalize_probabilities(
        data[["spe_star_prob", "spe_gal_prob", "spe_qso_prob"]].to_numpy(float)
    )
    methods = {
        "ours": (ours, ours_valid),
        "phz": (phz_probabilities, phz_valid),
        "spe": (spe_probabilities, spe_valid),
    }
    result: dict[str, object] = {
        "status": "N_FROZEN_CLASSIFIER_PHZ_SPE_EVALUATION_COMPLETE",
        "objects": len(data),
        "class_counts": {
            name: int((labels == target).sum())
            for target, name in enumerate(("STAR", "GALAXY", "QSO"))
        },
        "full_coverage": {},
        "common_ours_phz": {},
        "common_ours_spe": {},
        "common_all": {},
    }
    for name, (probabilities, valid) in methods.items():
        record = classification_metrics(probabilities[valid], labels[valid])
        record["coverage"] = float(valid.mean())
        result["full_coverage"][name] = record
    raw_record = classification_metrics(raw[raw_valid], labels[raw_valid])
    raw_record["coverage"] = float(raw_valid.mean())
    result["full_coverage"]["ours_raw"] = raw_record
    masks = {
        "common_ours_phz": ours_valid & phz_valid,
        "common_ours_spe": ours_valid & spe_valid,
        "common_all": ours_valid & phz_valid & spe_valid,
    }
    for mask_name, selected in masks.items():
        for name, (probabilities, _) in methods.items():
            if mask_name == "common_ours_spe" and name == "phz":
                continue
            if mask_name == "common_ours_phz" and name == "spe":
                continue
            result[mask_name][name] = classification_metrics(
                probabilities[selected], labels[selected]
            )
        result[mask_name]["n"] = int(selected.sum())
    result["paired_ours_minus_phz"] = paired_bootstrap(
        ours[masks["common_ours_phz"]],
        phz_probabilities[masks["common_ours_phz"]],
        labels[masks["common_ours_phz"]],
        owners[masks["common_ours_phz"]],
        draws=args.draws,
        seed=20261212,
    )
    result["paired_ours_minus_spe"] = paired_bootstrap(
        ours[masks["common_ours_spe"]],
        spe_probabilities[masks["common_ours_spe"]],
        labels[masks["common_ours_spe"]],
        owners[masks["common_ours_spe"]],
        draws=args.draws,
        seed=20261212,
    )
    result["paired_calibrated_minus_raw"] = paired_bootstrap(
        ours[ours_valid], raw[ours_valid], labels[ours_valid], owners[ours_valid],
        draws=args.draws, seed=20261212,
    )
    result["phz_official_bits"] = bit_metrics(data.phz_classification.to_numpy(float), labels)
    result["N_model_selection_performed"] = False
    result["threshold_selection_performed"] = False
    result["N_reference_target_read"] = True
    result["PHZ_read"] = True
    result["SPE_read"] = True
    result["evaluation_scope"] = (
        "DESI N disclosed development; one frozen inference, not a fresh blind test"
    )
    result["inputs"] = {
        "reference": sha256(args.reference),
        "phz": sha256(args.phz),
        "predictions": sha256(args.predictions),
        "prediction_audit": sha256(args.prediction_audit),
        "freeze": sha256(args.freeze_dir / "freeze.json"),
    }
    result["seconds"] = time.monotonic() - started
    (args.out / "metrics.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    (args.out / "complete.json").write_text(
        json.dumps({"metrics.json": sha256(args.out / "metrics.json")}, indent=1) + "\n"
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "objects": len(data),
                "common_ours_phz": result["common_ours_phz"]["n"],
                "common_ours_spe": result["common_ours_spe"]["n"],
                "ours_phz_BA": result["common_ours_phz"]["ours"]["balanced_accuracy"],
                "phz_BA": result["common_ours_phz"]["phz"]["balanced_accuracy"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
