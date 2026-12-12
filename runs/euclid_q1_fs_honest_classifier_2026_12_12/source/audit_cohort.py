from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

ROLES = ("train", "validation", "calibration", "test")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _pairs(frame: pd.DataFrame, guard_arcsec: float) -> np.ndarray:
    ra = np.deg2rad(frame.ra_deg.to_numpy(float))
    dec = np.deg2rad(frame.dec_deg.to_numpy(float))
    xyz = np.column_stack(
        [np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]
    )
    chord = 2.0 * np.sin(np.deg2rad(guard_arcsec / 3600.0) / 2.0)
    return cKDTree(xyz).query_pairs(chord, output_type="ndarray")


def cross_role_close_pairs(frame: pd.DataFrame, guard_arcsec: float = 10.0) -> int:
    pairs = _pairs(frame, guard_arcsec)
    roles = frame.role.to_numpy(str)
    return int(sum(roles[first] != roles[second] for first, second in pairs))


def _expected_deduplicated_ids(frame: pd.DataFrame) -> set[int]:
    work = frame.copy()
    source = work.source.astype("string").fillna("").str.strip()
    source_id = work.source_id.astype("string").fillna("").str.strip()
    identified = source.ne("") & source_id.ne("")
    work["identity"] = "object:" + work.object_id.astype(str)
    work.loc[identified, "identity"] = "source:" + source[identified] + ":" + source_id[identified]
    work["separation"] = pd.to_numeric(work.separation_arcsec, errors="coerce").fillna(np.inf)
    nearest = work.sort_values(["identity", "separation", "object_id"], kind="stable")
    nearest = nearest.drop_duplicates("identity", keep="first")
    return set(nearest.object_id.astype(np.int64))


def role_columns(role: str, *, include_test_labels: bool) -> list[str]:
    columns = [
        "object_id",
        "field",
        "tile",
        "source",
        "source_id",
        "separation_arcsec",
        "ra_deg",
        "dec_deg",
    ]
    if role != "test" or include_test_labels:
        columns.append("target")
    return columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-cohort", action="append", type=Path, required=True)
    parser.add_argument("--cohort-dir", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--pixel-features", type=Path, required=True)
    parser.add_argument("--pixel-index", type=Path, required=True)
    parser.add_argument("--pfinal", action="append", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-test-labels", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    checks: list[str] = []

    def check(condition: bool, name: str) -> None:
        if not condition:
            raise ValueError(f"independent audit failed: {name}")
        checks.append(name)

    columns = role_columns("test", include_test_labels=False)
    original = pd.concat(
        [pd.read_parquet(path, columns=columns) for path in args.source_cohort],
        ignore_index=True,
    )
    check(original.field.isin(["F", "S"]).all(), "source cohort is F/S only")
    expected_ids = _expected_deduplicated_ids(original)
    frames = {
        role: pd.read_parquet(
            args.cohort_dir / f"{role}.parquet",
            columns=[*role_columns(role, include_test_labels=args.include_test_labels),
                     "component", "role"],
        )
        for role in ROLES
    }
    combined = pd.concat(frames.values(), ignore_index=True)
    check(set(combined.object_id) == expected_ids, "deduplicated IDs match independent rule")
    check(not combined.object_id.duplicated().any(), "object IDs unique across roles")
    check(len(combined) == len(expected_ids), "deduplicated object count")
    for role, frame in frames.items():
        check(frame.role.eq(role).all(), f"{role} role column")
        check(frame.object_id.is_monotonic_increasing, f"{role} sorted IDs")
        if role != "test" or args.include_test_labels:
            check(set(frame.target) == {0, 1, 2}, f"{role} all classes")
            check(frame.target.eq(2).sum() >= 100, f"{role} QSO coverage")
            for field in ("F", "S"):
                selected = frame.loc[frame.field == field]
                check(set(selected.target) == {0, 1, 2}, f"{role} {field} all classes")
    for first_index, first in enumerate(ROLES):
        for second in ROLES[first_index + 1 :]:
            left = frames[first]
            right = frames[second]
            check(not set(left.object_id) & set(right.object_id), f"{first}/{second} ID disjoint")
            left_owners = set(zip(left.field, left.tile, strict=True))
            right_owners = set(zip(right.field, right.tile, strict=True))
            check(not left_owners & right_owners, f"{first}/{second} owner disjoint")
            check(
                not set(left.component) & set(right.component),
                f"{first}/{second} component disjoint",
            )
    check(cross_role_close_pairs(combined) == 0, "no cross-role pair below 10 arcsec")
    pairs = _pairs(combined, 10.0)
    components = combined.component.to_numpy(np.int64)
    check(
        all(components[first] == components[second] for first, second in pairs),
        "every close pair shares component",
    )
    owner_components = combined.groupby(["field", "tile"]).component.nunique()
    check(owner_components.eq(1).all(), "every owner belongs to one component")
    component_roles = combined.groupby("component").role.nunique()
    check(component_roles.eq(1).all(), "every component belongs to one role")
    identified = combined.source_id.notna() & combined.source_id.astype(str).str.len().gt(0)
    identities = combined.loc[identified, ["source", "source_id"]]
    check(not identities.duplicated().any(), "source identities unique after dedup")

    with np.load(args.features, allow_pickle=False) as bundle:
        check(
            set(bundle.files) == {"object_id", "role", "pixel84", "pfinal514"},
            "feature bundle target-free schema",
        )
        feature_ids = bundle["object_id"].astype(np.int64)
        feature_roles = bundle["role"].astype(str)
        pixel = bundle["pixel84"].astype(np.float32)
        pfinal = bundle["pfinal514"].astype(np.float32)
    expected_order = pd.concat(frames.values(), ignore_index=True)
    check(np.array_equal(feature_ids, expected_order.object_id), "feature ID order")
    check(np.array_equal(feature_roles, expected_order.role.to_numpy(str)), "feature role order")
    check(pixel.shape == (len(expected_order), 84), "pixel84 shape")
    check(pfinal.shape == (len(expected_order), 514), "pfinal514 shape")
    check(not np.isinf(pixel).any(), "pixel84 no inf")
    check(np.isfinite(pfinal).all(), "pfinal514 finite")

    index = pq.read_table(args.pixel_index, columns=["object_id", "cache_row"]).to_pandas()
    pixel_lookup = {
        int(value): int(row)
        for value, row in zip(index.object_id, index.cache_row, strict=True)
    }
    pixel_rows = np.array([pixel_lookup[int(value)] for value in feature_ids], dtype=np.int64)
    pixel_source = np.load(args.pixel_features, mmap_mode="r", allow_pickle=False)
    check(
        np.array_equal(pixel, pixel_source[pixel_rows], equal_nan=True),
        "pixel84 bitwise source alignment",
    )
    source_ids = []
    source_features = []
    for path in args.pfinal:
        with np.load(path, allow_pickle=False) as saved:
            source_ids.append(saved["object_id"].astype(np.int64))
            source_features.append(saved["features"].astype(np.float32))
    source_ids_array = np.concatenate(source_ids)
    source_feature_array = np.concatenate(source_features)
    lookup = {int(value): index for index, value in enumerate(source_ids_array)}
    rows = np.array([lookup[int(value)] for value in feature_ids], dtype=np.int64)
    check(np.array_equal(pfinal, source_feature_array[rows]), "pfinal514 bitwise source alignment")

    cohort_receipt = json.loads((args.cohort_dir / "complete.json").read_text())
    feature_receipt = json.loads((args.features.parent / "complete.json").read_text())
    for role in ROLES:
        check(
            cohort_receipt["outputs"][f"{role}.parquet"]
            == sha256(args.cohort_dir / f"{role}.parquet"),
            f"{role} output SHA",
        )
        check(
            cohort_receipt["roles"][role]["objects"] == len(frames[role]),
            f"{role} receipt count",
        )
    check(feature_receipt["outputs"]["features.npz"] == sha256(args.features), "feature output SHA")
    check(cohort_receipt["N_files_read"] is False, "cohort receipt no N files")
    check(feature_receipt["N_files_read"] is False, "feature receipt no N files")
    check(feature_receipt["labels_read"] is False, "feature receipt no labels")
    result = {
        "status": "FS_COHORT_FEATURES_INDEPENDENT_AUDIT_PASS",
        "checks": len(checks),
        "objects": len(combined),
        "roles": {role: len(frame) for role, frame in frames.items()},
        "components": int(combined.component.nunique()),
        "cross_role_close_pairs": 0,
        "producer_cohort_module_imported": False,
        "producer_feature_module_imported": False,
        "N_files_read": False,
        "N_rows_read": False,
        "test_target_read": bool(args.include_test_labels),
        "source_sha256": sha256(Path(__file__)),
    }
    (args.out / "audit.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
