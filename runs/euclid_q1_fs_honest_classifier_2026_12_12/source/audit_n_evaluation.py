from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.audit_evaluation import bootstrap  # noqa: E402
from source.audit_training import compare, metrics  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(raw, dtype=np.float64)
    valid = np.isfinite(raw).all(axis=1) & (raw >= 0).all(axis=1)
    total = raw.sum(axis=1)
    valid &= np.isfinite(total) & (total > 0)
    result = np.zeros_like(raw)
    result[valid] = raw[valid] / total[valid, None]
    return result, valid


def bits_metrics(bits: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    bits = np.asarray(bits, dtype=float)
    valid = np.isfinite(bits) & (bits >= 0)
    bits = np.where(valid, bits, -1).astype(np.int64)
    result: dict[str, object] = {"n_with_valid_bits": int(valid.sum()), "per_class": []}
    accepted_any = np.zeros(len(labels), dtype=bool)
    for target, name in enumerate(("STAR", "GALAXY", "QSO")):
        accepted = valid & ((bits & (1 << target)) != 0)
        accepted_any |= accepted
        result["per_class"].append(
            {
                "class": name,
                "accepted": int(accepted.sum()),
                "precision": float(precision_score(labels == target, accepted, zero_division=0)),
                "recall": float(recall_score(labels == target, accepted, zero_division=0)),
            }
        )
    result["accepted_any"] = int(accepted_any.sum())
    result["accepted_any_fraction"] = float(accepted_any.mean())
    result["multi_class"] = int((valid & ((bits & (bits - 1)) != 0)).sum())
    result["no_class"] = int((valid & (bits == 0)).sum())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--phz", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-audit", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = json.loads((args.results / "metrics.json").read_text())
    closure = json.loads((args.predictions.parent / "complete.json").read_text())
    prediction_audit = json.loads(args.prediction_audit.read_text())
    checks: list[str] = []

    def check(condition: bool, name: str) -> None:
        if not condition:
            raise ValueError(f"N evaluation audit failed: {name}")
        checks.append(name)

    check(closure["status"] == "N_PREDICTIONS_CLOSED_BEFORE_EVALUATION", "closure status")
    check(closure["labels_read"] is False, "prediction labels unread")
    check(prediction_audit["status"] == "N_PREDICTION_CLOSURE_AUDIT_PASS", "closure audit")
    check(prediction_audit["predictions_sha256"] == sha256(args.predictions), "prediction SHA")
    check(report["inputs"]["prediction_audit"] == sha256(args.prediction_audit), "report audit SHA")
    check(report["inputs"]["predictions"] == sha256(args.predictions), "report prediction SHA")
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
    data = reference.merge(ours_frame, on="object_id", how="left", validate="one_to_one")
    data = data.merge(phz, on="object_id", how="left", validate="one_to_one")
    labels = data.target.to_numpy(np.int64)
    owners = data.owner_tile.to_numpy(np.int64)
    ours, ours_valid = normalize(data[["ours_0", "ours_1", "ours_2"]].to_numpy(float))
    raw, raw_valid = normalize(data[["raw_0", "raw_1", "raw_2"]].to_numpy(float))
    phz_probabilities, phz_valid = normalize(
        data[["phz_star_prob", "phz_gal_prob", "phz_qso_prob"]].to_numpy(float)
    )
    spe_probabilities, spe_valid = normalize(
        data[["spe_star_prob", "spe_gal_prob", "spe_qso_prob"]].to_numpy(float)
    )
    methods = {
        "ours": (ours, ours_valid),
        "phz": (phz_probabilities, phz_valid),
        "spe": (spe_probabilities, spe_valid),
    }
    check(report["objects"] == len(data), "object count")
    compare(
        report["class_counts"],
        {
            name: int((labels == target).sum())
            for target, name in enumerate(("STAR", "GALAXY", "QSO"))
        },
        "class_counts",
        checks,
    )
    full = {}
    for name, (probabilities, valid) in methods.items():
        record = metrics(probabilities[valid], labels[valid])
        record["coverage"] = float(valid.mean())
        full[name] = record
    raw_record = metrics(raw[raw_valid], labels[raw_valid])
    raw_record["coverage"] = float(raw_valid.mean())
    full["ours_raw"] = raw_record
    compare(report["full_coverage"], full, "full_coverage", checks)
    masks = {
        "common_ours_phz": ours_valid & phz_valid,
        "common_ours_spe": ours_valid & spe_valid,
        "common_all": ours_valid & phz_valid & spe_valid,
    }
    for mask_name, selected in masks.items():
        actual = {}
        for name, (probabilities, _) in methods.items():
            if mask_name == "common_ours_spe" and name == "phz":
                continue
            if mask_name == "common_ours_phz" and name == "spe":
                continue
            actual[name] = metrics(probabilities[selected], labels[selected])
        actual["n"] = int(selected.sum())
        compare(report[mask_name], actual, mask_name, checks)
    for key, baseline, mask_name in (
        ("paired_ours_minus_phz", phz_probabilities, "common_ours_phz"),
        ("paired_ours_minus_spe", spe_probabilities, "common_ours_spe"),
    ):
        selected = masks[mask_name]
        expected = report[key]
        actual = bootstrap(
            ours[selected], baseline[selected], labels[selected], owners[selected],
            draws=expected["draws"], seed=expected["seed"],
        )
        compare(expected, actual, key, checks)
    expected = report["paired_calibrated_minus_raw"]
    actual = bootstrap(
        ours[ours_valid], raw[ours_valid], labels[ours_valid], owners[ours_valid],
        draws=expected["draws"], seed=expected["seed"],
    )
    compare(expected, actual, "paired_calibrated_minus_raw", checks)
    compare(
        report["phz_official_bits"],
        bits_metrics(data.phz_classification.to_numpy(float), labels),
        "phz_official_bits",
        checks,
    )
    check(report["N_model_selection_performed"] is False, "no N model selection")
    check(report["threshold_selection_performed"] is False, "no N threshold selection")
    complete = json.loads((args.results / "complete.json").read_text())
    check(complete["metrics.json"] == sha256(args.results / "metrics.json"), "metrics output SHA")
    result = {
        "status": "N_EVALUATION_INDEPENDENT_AUDIT_PASS",
        "checks": len(checks),
        "objects": len(data),
        "producer_evaluation_module_imported": False,
        "producer_metric_module_imported": False,
        "N_model_selection_performed": False,
        "source_sha256": sha256(Path(__file__)),
    }
    (args.out / "audit.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
