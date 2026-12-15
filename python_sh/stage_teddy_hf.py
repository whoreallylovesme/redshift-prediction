from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

REPOSITORY = "whoreallylovesme/teddy-happy-photoz"
CHANNELS = ("g", "r", "i", "z", "W1", "W2")
IMAGE_DTYPE = np.dtype("<f4")
IMAGE_SHAPE = (6, 112, 112)
MIN_FREE_BYTES = 20 * 1024**3
COLUMNS = ["object_id", "split", "z_spec", "image", "height", "width", "channels"]


@dataclass(frozen=True, slots=True)
class CatalogRow:
    catalog_row: int
    z_spec: float


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def read_catalog(path: Path) -> dict[int, CatalogRow]:
    rows: dict[int, CatalogRow] = {}
    catalog_row = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 12:
                raise ValueError(f"Unexpected catalogue row in {path}")
            object_id = int(fields[0])
            rows[object_id] = CatalogRow(catalog_row=catalog_row, z_spec=float(fields[6]))
            catalog_row += 1
    if not rows:
        raise ValueError(f"Empty catalogue: {path}")
    return rows


def catalog_counts(path: Path) -> dict[str, int]:
    seen: set[int] = set()
    raw_rows = 0
    duplicate_rows = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            object_id = int(line.split()[0])
            raw_rows += 1
            duplicate_rows += int(object_id in seen)
            seen.add(object_id)
    return {
        "raw_rows": raw_rows,
        "unique_object_ids": len(seen),
        "duplicate_rows_last_wins": duplicate_rows,
    }


def load_ledger_shards(path: Path, split: str) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = cast(dict[str, Any], json.loads(line))
            latest[str(record["path"])] = record
    prefix = f"data/teddy/{split}-"
    records = [record for name, record in latest.items() if name.startswith(prefix)]
    records.sort(key=lambda record: str(record["path"]))
    if not records:
        raise ValueError(f"No Teddy {split} shards in {path}")
    expected_count = int(str(records[0]["path"]).rsplit("-of-", 1)[1].split(".", 1)[0])
    if len(records) != expected_count:
        raise ValueError(f"Teddy {split}: ledger has {len(records)} of {expected_count} shards")
    for index, record in enumerate(records):
        name = str(record["path"])
        expected_name = f"data/teddy/{split}-{index:05d}-of-{expected_count:05d}.parquet"
        if name != expected_name:
            raise ValueError(f"Unexpected shard sequence: {name}, expected {expected_name}")
        if int(record["rows"]) <= 0 or int(record["bytes"]) <= 0:
            raise ValueError(f"Invalid shard size or row count in {name}")
        digest = str(record["sha256"])
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"Invalid SHA-256 in {name}")
    return records


def verify_shard(path: Path, expected_bytes: int, expected_sha256: str) -> None:
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"Shard size mismatch for {path}: {actual_bytes} != {expected_bytes}")
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"Shard SHA-256 mismatch for {path}")


def central_crop_chw(
    payload: bytes, height: int, width: int, channels: int, crop_size: int
) -> npt.NDArray[np.float32]:
    if height <= 0 or width <= 0 or channels <= 0 or crop_size <= 0:
        raise ValueError("Image dimensions and crop size must be positive")
    if crop_size > height or crop_size > width:
        raise ValueError(f"Crop {crop_size} exceeds image shape {(height, width)}")
    expected_bytes = height * width * channels * IMAGE_DTYPE.itemsize
    if len(payload) != expected_bytes:
        raise ValueError(f"Image byte size {len(payload)} != {expected_bytes}")
    image = np.frombuffer(payload, dtype=IMAGE_DTYPE).reshape(height, width, channels)
    top = (height - crop_size) // 2
    left = (width - crop_size) // 2
    crop = image[top : top + crop_size, left : left + crop_size].transpose(2, 0, 1)
    return np.ascontiguousarray(crop, dtype=IMAGE_DTYPE)


def extract_shard(
    path: Path, catalog: dict[int, CatalogRow], crop_size: int = 112
) -> tuple[npt.NDArray[np.float32], list[dict[str, Any]]]:
    parquet = pq.ParquetFile(path)
    images = np.empty((parquet.metadata.num_rows, 6, crop_size, crop_size), dtype=IMAGE_DTYPE)
    metadata: list[dict[str, Any]] = []
    output_row = 0
    for batch in parquet.iter_batches(batch_size=128, columns=COLUMNS):
        columns = batch.to_pydict()
        for source_row, object_id_value in enumerate(columns["object_id"]):
            object_id = int(object_id_value)
            if object_id not in catalog:
                raise ValueError(f"Object {object_id} has no catalogue row")
            height = int(columns["height"][source_row])
            width = int(columns["width"][source_row])
            channels = int(columns["channels"][source_row])
            if (height, width, channels) != (224, 224, 6):
                raise ValueError(
                    f"Unexpected Teddy image shape {(height, width, channels)} for {object_id}"
                )
            images[output_row] = central_crop_chw(
                cast(bytes, columns["image"][source_row]), height, width, channels, crop_size
            )
            catalogue = catalog[object_id]
            shard_z = columns["z_spec"][source_row]
            if shard_z is None or not np.isclose(
                float(shard_z), catalogue.z_spec, rtol=1e-8, atol=1e-8
            ):
                raise ValueError(
                    f"z_spec mismatch for {object_id}: shard versus last catalogue row"
                )
            metadata.append(
                {
                    "object_id": object_id,
                    "catalog_row": catalogue.catalog_row,
                    "split": str(columns["split"][source_row]),
                    "z_spec": catalogue.z_spec,
                    "source_shard": path.name,
                    "source_row": output_row,
                }
            )
            output_row += 1
    if output_row != len(images):
        raise AssertionError("Parquet row count changed while reading")
    return images, metadata


def ensure_free_space(path: Path, required_bytes: int, minimum_free_bytes: int) -> None:
    free = shutil.disk_usage(path).free
    if free < required_bytes + minimum_free_bytes:
        raise OSError(
            f"Disk admission failed at {path}: free={free}, required={required_bytes}, "
            f"reserve={minimum_free_bytes}"
        )


def download_shard(
    record: dict[str, Any], staging: Path, minimum_free_bytes: int, attempts: int = 6
) -> Path:
    remote_path = str(record["path"])
    expected_bytes = int(record["bytes"])
    expected_sha256 = str(record["sha256"])
    staging.mkdir(parents=True, exist_ok=True)
    ensure_free_space(staging, expected_bytes, minimum_free_bytes)
    url = (
        f"https://huggingface.co/datasets/{REPOSITORY}/resolve/main/"
        f"{urllib.parse.quote(remote_path, safe='/')}?download=true"
    )
    temporary = staging / f"{Path(remote_path).name}.owned-download"
    completed = staging / Path(remote_path).name
    for attempt in range(attempts):
        try:
            if temporary.exists():
                temporary.unlink()
            if completed.exists():
                completed.unlink()
            request = urllib.request.Request(url, headers={"User-Agent": "teddy-rerun/1.0"})
            digest = hashlib.sha256()
            size = 0
            with (
                urllib.request.urlopen(request, timeout=180) as response,
                temporary.open("wb") as stream,
            ):
                while True:
                    block = response.read(8 << 20)
                    if not block:
                        break
                    stream.write(block)
                    digest.update(block)
                    size += len(block)
                stream.flush()
                os.fsync(stream.fileno())
            if size != expected_bytes or digest.hexdigest() != expected_sha256:
                raise ValueError(
                    f"Download verification failed for {remote_path}: size={size}, "
                    f"sha256={digest.hexdigest()}"
                )
            os.replace(temporary, completed)
            verify_shard(completed, expected_bytes, expected_sha256)
            return completed
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            ValueError,
        ) as error:
            if isinstance(error, urllib.error.HTTPError) and error.code not in (
                408,
                409,
                423,
                429,
                500,
                502,
                503,
                504,
            ):
                raise
            if temporary.exists():
                temporary.unlink()
            if completed.exists():
                completed.unlink()
            if attempt + 1 == attempts:
                raise
            delay = min(30.0, 2.0**attempt)
            print(f"Retry {attempt + 1} for {remote_path} after {error}; sleep={delay}", flush=True)
            time.sleep(delay)
    raise AssertionError("unreachable")


def metadata_table(rows: list[dict[str, Any]]) -> pa.Table:
    schema = pa.schema(
        [
            pa.field("object_id", pa.int64(), nullable=False),
            pa.field("catalog_row", pa.int64(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("z_spec", pa.float64(), nullable=False),
            pa.field("source_shard", pa.string(), nullable=False),
            pa.field("source_row", pa.int32(), nullable=False),
            pa.field("array_index", pa.int64(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(rows, schema=schema)


def write_parquet_atomic(table: pa.Table, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary, compression="zstd", compression_level=1)
    os.replace(temporary, path)


def receipt_matches(
    path: Path,
    record: dict[str, Any],
    offset: int,
    accepted_source_sha256: set[str],
    metadata_path: Path,
) -> bool:
    if not path.is_file() or not metadata_path.is_file():
        return False
    receipt = cast(dict[str, Any], json.loads(path.read_text()))
    receipt_ledger_sha256 = receipt.get("ledger_sha256", receipt.get("sha256"))
    receipt_ledger_bytes = receipt.get("ledger_bytes", receipt.get("bytes"))
    return (
        receipt.get("source_sha256") in accepted_source_sha256
        and receipt_ledger_sha256 == record["sha256"]
        and receipt_ledger_bytes == record["bytes"]
        and receipt.get("array_start") == offset
        and receipt.get("rows") == record["rows"]
    )


def validate_resume_state(
    previous: dict[str, Any], current: dict[str, Any], resume_source_sha256: str | None
) -> set[str]:
    current_source = str(current["source_sha256"])
    if previous == current:
        return {current_source}
    previous_source = str(previous.get("source_sha256"))
    if resume_source_sha256 is not None and previous_source == resume_source_sha256:
        migrated = dict(previous)
        migrated["source_sha256"] = current_source
        if migrated == current:
            return {previous_source, current_source}
    raise ValueError("Teddy resume state differs; refusing to mix acquisitions")


def stage_split(
    release_root: Path,
    output_root: Path,
    split: str,
    minimum_free_bytes: int,
    max_shards: int | None,
    resume_source_sha256: str | None,
) -> dict[str, Any] | None:
    output_root.mkdir(parents=True, exist_ok=True)
    ledger_path = release_root / "upload_ledger.jsonl"
    records = load_ledger_shards(ledger_path, split)
    if max_shards is not None:
        records = records[:max_shards]
    catalog_path = release_root / "catalogs/teddy_happy_orig/Teddy" / f"teddy_{split}"
    catalog = read_catalog(catalog_path)
    expected_rows = sum(int(record["rows"]) for record in records)
    expected_bytes = expected_rows * IMAGE_DTYPE.itemsize * int(np.prod(IMAGE_SHAPE))
    largest_shard = max(int(record["bytes"]) for record in records)
    final_image = output_root / f"teddy_{split}_images.npy"
    final_metadata = output_root / f"teddy_{split}_metadata.parquet"
    final_receipt = output_root / f"teddy_{split}_receipt.json"
    if final_receipt.is_file() and final_image.is_file() and final_metadata.is_file():
        print(f"Teddy {split} already complete; skipping", flush=True)
        return cast(dict[str, Any], json.loads(final_receipt.read_text()))
    if any(path.exists() for path in (final_image, final_metadata, final_receipt)):
        raise FileExistsError(f"Incomplete final Teddy {split} outputs need explicit review")
    ensure_free_space(output_root, expected_bytes + largest_shard, minimum_free_bytes)

    work = output_root / "_work" / split
    metadata_dir = work / "metadata"
    receipt_dir = work / "receipts"
    staging = output_root / "_staging" / split
    for directory in (work, metadata_dir, receipt_dir, staging):
        directory.mkdir(parents=True, exist_ok=True)
    partial_image = work / "images.partial.npy"
    source_sha256 = sha256_file(Path(__file__).resolve())
    ledger_sha256 = sha256_file(ledger_path)
    state_path = work / "state.json"
    state = {
        "dataset": "teddy",
        "split": split,
        "rows": expected_rows,
        "shape": list(IMAGE_SHAPE),
        "dtype": str(IMAGE_DTYPE),
        "source_sha256": source_sha256,
        "ledger_sha256": ledger_sha256,
        "selected_shards": [record["path"] for record in records],
    }
    accepted_source_sha256 = {source_sha256}
    if state_path.exists():
        previous = cast(dict[str, Any], json.loads(state_path.read_text()))
        accepted_source_sha256 = validate_resume_state(previous, state, resume_source_sha256)
    else:
        if partial_image.exists():
            raise FileExistsError(f"Partial image exists without state: {partial_image}")
        atomic_json(state_path, state)
    images: np.memmap
    if partial_image.exists():
        images = cast(np.memmap, np.load(partial_image, mmap_mode="r+", allow_pickle=False))
        if images.shape != (expected_rows, *IMAGE_SHAPE) or images.dtype != IMAGE_DTYPE:
            raise ValueError(f"Partial image schema mismatch for Teddy {split}")
    else:
        images = np.lib.format.open_memmap(
            partial_image,
            mode="w+",
            dtype=IMAGE_DTYPE,
            shape=(expected_rows, *IMAGE_SHAPE),
        )

    offset = 0
    started = time.monotonic()
    for record in records:
        shard_name = Path(str(record["path"])).name
        rows = int(record["rows"])
        metadata_path = metadata_dir / f"{shard_name}.metadata.parquet"
        shard_receipt_path = receipt_dir / f"{shard_name}.json"
        if receipt_matches(
            shard_receipt_path, record, offset, accepted_source_sha256, metadata_path
        ):
            print(f"Teddy {split} {shard_name}: verified receipt; skipping", flush=True)
            offset += rows
            continue
        ensure_free_space(output_root, int(record["bytes"]), minimum_free_bytes)
        shard_path = download_shard(record, staging, minimum_free_bytes)
        shard_started = time.monotonic()
        try:
            cropped, metadata = extract_shard(shard_path, catalog)
        finally:
            shard_path.unlink(missing_ok=True)
        if len(cropped) != rows or len(metadata) != rows:
            raise ValueError(f"Ledger row count mismatch for {shard_name}")
        if any(row["split"] != split for row in metadata):
            raise ValueError(f"Wrong split marker inside {shard_name}")
        for index, row in enumerate(metadata):
            row["array_index"] = offset + index
        images[offset : offset + rows] = cropped
        images.flush()
        write_parquet_atomic(metadata_table(metadata), metadata_path)
        receipt = {
            **record,
            "ledger_sha256": record["sha256"],
            "array_start": offset,
            "array_stop": offset + rows,
            "source_sha256": source_sha256,
            "elapsed_seconds": time.monotonic() - shard_started,
            "temporary_shard_released": not shard_path.exists(),
            "free_bytes_after": shutil.disk_usage(output_root).free,
        }
        atomic_json(shard_receipt_path, receipt)
        offset += rows
        print(
            f"Teddy {split} {shard_name}: rows={rows}, completed={offset}/{expected_rows}, "
            f"free_gib={shutil.disk_usage(output_root).free / 1024**3:.2f}, "
            f"elapsed={time.monotonic() - started:.1f}s",
            flush=True,
        )
        del cropped, metadata
    del images

    full_shard_count = len(load_ledger_shards(ledger_path, split))
    if len(records) < full_shard_count:
        atomic_json(
            work / "partial_acquisition.json",
            {
                "status": "PARTIAL",
                "rows": offset,
                "shards": len(records),
                "full_shards": full_shard_count,
            },
        )
        return None
    if offset != expected_rows:
        raise AssertionError("Final row count mismatch")

    all_metadata: list[dict[str, Any]] = []
    for record in records:
        shard_name = Path(str(record["path"])).name
        table = pq.read_table(metadata_dir / f"{shard_name}.metadata.parquet")
        all_metadata.extend(table.to_pylist())
    if [row["array_index"] for row in all_metadata] != list(range(expected_rows)):
        raise ValueError(f"Non-contiguous array indices for Teddy {split}")
    object_ids = [int(row["object_id"]) for row in all_metadata]
    if len(set(object_ids)) != expected_rows:
        raise ValueError(f"Duplicate image object_id in Teddy {split}")
    table = metadata_table(all_metadata)
    write_parquet_atomic(table, final_metadata)
    os.replace(partial_image, final_image)
    z_values = np.asarray([row["z_spec"] for row in all_metadata], dtype=np.float64)
    result = {
        "status": "COMPLETE",
        "dataset": "teddy",
        "split": split,
        "rows": expected_rows,
        "images": final_image.name,
        "metadata": final_metadata.name,
        "shape": [expected_rows, *IMAGE_SHAPE],
        "dtype": "float32 little-endian",
        "layout": "NCHW",
        "channel_order": list(CHANNELS),
        "crop": "central 112x112 from source 224x224",
        "image_bytes": final_image.stat().st_size,
        "image_sha256": sha256_file(final_image),
        "metadata_sha256": sha256_file(final_metadata),
        "z_spec_min": float(z_values.min()),
        "z_spec_max": float(z_values.max()),
        "catalogue": catalog_counts(catalog_path),
        "ledger_sha256": ledger_sha256,
        "source_sha256": source_sha256,
        "elapsed_seconds": time.monotonic() - started,
        "free_bytes_after": shutil.disk_usage(output_root).free,
    }
    atomic_json(final_receipt, result)
    print(f"CLOSED Teddy {split}: {expected_rows} rows", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    parser.add_argument("--max-shards", type=int)
    parser.add_argument("--min-free-gib", type=float, default=20.0)
    parser.add_argument("--resume-source-sha256")
    args = parser.parse_args()
    if args.max_shards is not None and args.max_shards < 1:
        raise ValueError("--max-shards must be positive")
    minimum = int(args.min_free_gib * 1024**3)
    if minimum < MIN_FREE_BYTES:
        raise ValueError("The free-disk reserve must be at least 20 GiB")
    results = []
    for split in args.splits:
        result = stage_split(
            args.release_root,
            args.output_root,
            split,
            minimum,
            args.max_shards,
            args.resume_source_sha256,
        )
        if result is not None:
            results.append(result)
    if len(results) == len(args.splits):
        atomic_json(
            args.output_root / "manifest.json",
            {
                "schema_version": 1,
                "dataset": "teddy",
                "source": f"hf:{REPOSITORY}",
                "source_image_shape": [224, 224, 6],
                "processed_image_shape": [112, 112, 6],
                "stored_layout": "NCHW",
                "stored_dtype": "float32 little-endian",
                "channel_order": list(CHANNELS),
                "generic_4ch": "channels g,r,i,z; model runners resize 112 to 224",
                "capsnet_6ch": "central 64x64 crop of stored 112x112",
                "catalogue_duplicates": "last catalogue row wins; predictions never select labels",
                "splits": results,
            },
        )
        print("ACQUISITION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
