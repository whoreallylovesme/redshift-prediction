from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _catalog(path: Path) -> dict[int, tuple[int, float, np.ndarray]]:
    rows: dict[int, tuple[int, float, np.ndarray]] = {}
    catalog_row = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 12:
                raise ValueError(f"Malformed catalogue row in {path}")
            rows[int(fields[0])] = (
                catalog_row,
                float(fields[6]),
                np.asarray([float(value) for value in fields[7:12]], dtype=np.float64),
            )
            catalog_row += 1
    return rows


def _write_new_json(path: Path, value: dict[str, Any], compact: bool = False) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite manifest output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        if compact:
            json.dump(value, stream, allow_nan=False, separators=(",", ":"))
        else:
            json.dump(value, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, path)


def build_manifest(data_root: Path, catalog_root: Path, output: Path) -> dict[str, Any]:
    data_root = data_root.resolve()
    catalog_root = catalog_root.resolve()
    output = output.resolve()
    receipt_path = output.with_name("data_manifest_receipt.json")
    if output.exists() or receipt_path.exists():
        raise FileExistsError(f"Manifest attempt already exists: {output}")
    source_manifest_path = data_root / "manifest.json"
    source_manifest = cast(
        dict[str, Any], json.loads(source_manifest_path.read_text(encoding="utf-8"))
    )
    grouped: dict[str, list[dict[str, Any]]] = {}
    split_provenance: dict[str, Any] = {}
    counts: dict[str, int] = {}
    for split in "ABCD":
        split_receipt_path = data_root / f"teddy_{split}_receipt.json"
        split_receipt = cast(
            dict[str, Any], json.loads(split_receipt_path.read_text(encoding="utf-8"))
        )
        if split_receipt.get("status") != "COMPLETE":
            raise ValueError(f"Incomplete source split: {split}")
        image_path = data_root / str(split_receipt["images"])
        metadata_path = data_root / str(split_receipt["metadata"])
        images = np.load(image_path, mmap_mode="r", allow_pickle=False)
        metadata = pd.read_parquet(metadata_path)
        if (
            images.ndim != 4
            or images.shape[1:] != (6, 112, 112)
            or images.dtype != np.dtype("<f4")
            or len(images) != len(metadata)
            or len(metadata) != int(split_receipt["rows"])
        ):
            raise ValueError(f"Source schema mismatch for Teddy {split}")
        if metadata["object_id"].duplicated().any() or not np.array_equal(
            metadata["array_index"].to_numpy(), np.arange(len(metadata))
        ):
            raise ValueError(f"Source identity mismatch for Teddy {split}")
        catalog = _catalog(catalog_root / f"teddy_{split}")
        relative_image = os.path.relpath(image_path, output.parent)
        rows: list[dict[str, Any]] = []
        for row in metadata.itertuples(index=False):
            object_id = int(row.object_id)
            if object_id not in catalog:
                raise ValueError(f"Object {object_id} is absent from Teddy {split} catalogue")
            catalog_row, z_spec, features = catalog[object_id]
            if (
                int(row.catalog_row) != catalog_row
                or str(row.split) != split
                or not np.isclose(float(row.z_spec), z_spec, rtol=0, atol=1e-12)
                or not np.isfinite(z_spec)
                or z_spec < 0
            ):
                raise ValueError(f"Catalogue alignment mismatch for {split}/{object_id}")
            rows.append(
                {
                    "object_id": object_id,
                    "catalog_row": catalog_row,
                    "array_index": int(row.array_index),
                    "image_path": relative_image,
                    "z_spec": z_spec,
                    "features": [
                        float(value) if np.isfinite(value) else None for value in features
                    ],
                }
            )
        grouped[split] = rows
        counts[split] = len(rows)
        split_provenance[split] = {
            "receipt": split_receipt,
            "receipt_sha256": _sha256(split_receipt_path),
            "metadata_sha256": _sha256(metadata_path),
        }
    manifest = {
        "schema": "TEDDY_SHARED_NPY_CLIP_V1",
        "dataset": "teddy",
        "input_image_side": 112,
        "model_image_side": 64,
        "stored_layout": "NCHW",
        "stored_dtype": "float32 little-endian",
        "channel_order": ["g", "r", "i", "z", "W1", "W2"],
        "feature_names": ["feat1", "feat2", "feat3", "feat4", "feat5"],
        "image_reference": (
            "image_path is a shared four-dimensional NPY; array_index selects the row"
        ),
        "catalogue_policy": "last row wins; catalogue row numbers include duplicate rows",
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": _sha256(source_manifest_path),
        "source_dataset": source_manifest.get("source"),
        "split_provenance": split_provenance,
        "splits": grouped,
    }
    _write_new_json(output, manifest, compact=True)
    receipt = {
        "status": "COMPLETE",
        "created_at": datetime.now().astimezone().isoformat(),
        "manifest": str(output),
        "manifest_sha256": _sha256(output),
        "manifest_bytes": output.stat().st_size,
        "rows": counts,
        "source_manifest_sha256": manifest["source_manifest_sha256"],
        "builder_sha256": _sha256(Path(__file__).resolve()),
        "image_copies_created": 0,
    }
    _write_new_json(receipt_path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--catalog-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    receipt = build_manifest(args.data_root, args.catalog_root, args.output)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
