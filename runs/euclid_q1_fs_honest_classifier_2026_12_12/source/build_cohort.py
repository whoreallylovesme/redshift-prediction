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

from source.cohort import ROLES, deduplicate_sources, spatial_components, split_roles  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def id_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.int64).tobytes()).hexdigest()


def counts(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "objects": len(frame),
        "components": int(frame.component.nunique()),
        "owners": int(frame[["field", "tile"]].drop_duplicates().shape[0]),
        "classes": {
            str(int(key)): int(value) for key, value in frame.target.value_counts().items()
        },
        "fields": {str(key): int(value) for key, value in frame.field.value_counts().items()},
        "sources": {str(key): int(value) for key, value in frame.source.value_counts().items()},
        "ids_sha256": id_sha256(frame.object_id.to_numpy(np.int64)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-qso", type=int, default=100)
    args = parser.parse_args()
    started = time.monotonic()
    if len(args.cohort) != 3 or {path.stem for path in args.cohort} != {"train", "valid", "test"}:
        raise ValueError("exactly the three materialized F/S cohort files are required")
    args.out.mkdir(parents=True, exist_ok=False)
    columns = [
        "object_id",
        "field",
        "tile",
        "source",
        "source_id",
        "target",
        "separation_arcsec",
        "ra_deg",
        "dec_deg",
    ]
    frame = pd.concat(
        [pd.read_parquet(path, columns=columns) for path in args.cohort], ignore_index=True
    )
    deduplicated = deduplicate_sources(frame)
    removed = frame.loc[~frame.object_id.isin(deduplicated.object_id)]
    components = spatial_components(deduplicated)
    roles = split_roles(deduplicated, components, min_qso=args.min_qso)
    role_counts = {}
    for role in ROLES:
        selected = roles[role]
        selected.to_parquet(args.out / f"{role}.parquet", index=False)
        role_counts[role] = counts(selected)
    report = {
        "status": "FS_GUARDED_CLASSIFICATION_COHORT_COMPLETE",
        "input_objects": len(frame),
        "deduplicated_objects": len(deduplicated),
        "removed_duplicate_detections": len(removed),
        "removed_by_class": {
            str(int(key)): int(value) for key, value in removed.target.value_counts().items()
        },
        "removed_by_source": {
            str(key): int(value) for key, value in removed.source.value_counts().items()
        },
        "components": int(deduplicated.assign(component=components).component.nunique()),
        "guard_arcsec": 10.0,
        "split_seed": 20261212,
        "split_attempt": "single frozen StratifiedGroupKFold(7)",
        "roles": role_counts,
        "N_files_read": False,
        "N_rows_read": False,
        "test_target_use": "stratification only; no fitting, selection, calibration or prediction",
        "inputs": {str(path): sha256(path) for path in args.cohort},
        "outputs": {
            f"{role}.parquet": sha256(args.out / f"{role}.parquet") for role in ROLES
        },
        "source_sha256": {
            "cohort.py": sha256(Path(__file__).with_name("cohort.py")),
            "build_cohort.py": sha256(Path(__file__)),
        },
        "seconds": time.monotonic() - started,
    }
    (args.out / "complete.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
