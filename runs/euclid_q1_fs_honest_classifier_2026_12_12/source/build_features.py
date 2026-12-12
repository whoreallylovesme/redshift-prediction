from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.features import align_feature_rows, load_cohort_identifiers  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--pixel-features", type=Path, required=True)
    parser.add_argument("--pixel-index", type=Path, required=True)
    parser.add_argument("--pfinal", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    if len(args.pfinal) != 3 or {path.parent.name for path in args.pfinal} != {
        "pfinal_train_v2",
        "pfinal_valid_v2",
        "pfinal_test_v2",
    }:
        raise ValueError("exactly three materialized F/S P_final files are required")
    args.out.mkdir(parents=True, exist_ok=False)
    ids, roles = load_cohort_identifiers(args.cohort_dir)
    index = pq.read_table(
        args.pixel_index, columns=["object_id", "cache_row"]
    ).to_pandas()
    pixel_values = np.load(args.pixel_features, mmap_mode="r", allow_pickle=False)
    pixel = align_feature_rows(
        ids,
        index.object_id.to_numpy(np.int64),
        pixel_values,
        source_rows=index.cache_row.to_numpy(np.int64),
        name="pixel84",
    )
    if pixel.shape[1] != 84:
        raise ValueError("pixel feature dimension differs from 84")
    pfinal_ids = []
    pfinal_values = []
    for path in args.pfinal:
        with np.load(path, allow_pickle=False) as saved:
            pfinal_ids.append(saved["object_id"].astype(np.int64))
            pfinal_values.append(saved["features"].astype(np.float32))
    pfinal = align_feature_rows(
        ids,
        np.concatenate(pfinal_ids),
        np.concatenate(pfinal_values),
        name="pfinal514",
    )
    if pfinal.shape[1] != 514 or not np.isfinite(pfinal).all():
        raise ValueError("invalid P_final features")
    np.savez(
        args.out / "features.npz",
        object_id=ids,
        role=roles.astype(str),
        pixel84=pixel.astype(np.float32),
        pfinal514=pfinal.astype(np.float32),
    )
    unique_roles, role_counts = np.unique(roles, return_counts=True)
    report = {
        "status": "FS_TARGET_FREE_CLASSIFICATION_FEATURES_COMPLETE",
        "objects": len(ids),
        "roles": dict(zip(unique_roles.tolist(), role_counts.tolist(), strict=True)),
        "schema": {"pixel84": 84, "pfinal514": 514, "fused_order": "pixel84 then pfinal514"},
        "pixel_nan": int(np.isnan(pixel).sum()),
        "labels_read": False,
        "test_target_read": False,
        "N_files_read": False,
        "N_rows_read": False,
        "inputs": {
            "cohort": {
                role: sha256(args.cohort_dir / f"{role}.parquet")
                for role in ("train", "validation", "calibration", "test")
            },
            "pixel_features": sha256(args.pixel_features),
            "pixel_index": sha256(args.pixel_index),
            "pfinal": {str(path): sha256(path) for path in args.pfinal},
        },
        "outputs": {"features.npz": sha256(args.out / "features.npz")},
        "source_sha256": {
            "features.py": sha256(Path(__file__).with_name("features.py")),
            "build_features.py": sha256(Path(__file__)),
        },
        "seconds": time.monotonic() - started,
    }
    (args.out / "complete.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
