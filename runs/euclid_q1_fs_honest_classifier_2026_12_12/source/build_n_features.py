from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.n_inference import (  # noqa: E402
    load_n_identifiers,
    validate_n_feature_block,
    validate_n_freeze,
)
from source.n_runtime import PROCESSED, STATE, PfinalFeatureRuntime  # noqa: E402
from source.pixel_features import image_features  # noqa: E402


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--raw14", type=Path, required=True)
    parser.add_argument("--image-index", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--test-audit", type=Path, required=True)
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--mem-frac", type=float, default=0.05)
    parser.add_argument("--max-objects", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    freeze = json.loads((args.freeze_dir / "freeze.json").read_text())
    test_audit = json.loads(args.test_audit.read_text())
    validate_n_freeze(freeze, test_audit)
    reference_ids = load_n_identifiers(args.reference)
    ids = reference_ids[: args.max_objects] if args.max_objects else reference_ids
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    if args.device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("one selected CUDA device required")
        torch.cuda.set_per_process_memory_fraction(args.mem_frac)
    runtime = PfinalFeatureRuntime(
        args.raw14,
        image_index=args.image_index,
        processed=args.processed,
        state_path=args.state,
        device=args.device,
    )
    pixel = np.lib.format.open_memmap(
        args.out / "pixel84.npy", mode="w+", dtype=np.float32, shape=(len(ids), 84)
    )
    pfinal = np.lib.format.open_memmap(
        args.out / "pfinal514.npy", mode="w+", dtype=np.float32, shape=(len(ids), 514)
    )
    for begin in range(0, len(ids), args.batch):
        object_ids = ids[begin : begin + args.batch]
        batch_pfinal = runtime.features(object_ids)
        batch_pixel, names = image_features(
            runtime.images(object_ids), runtime.normalizer["image"]
        )
        validate_n_feature_block(batch_pixel, batch_pfinal, len(object_ids))
        pixel[begin : begin + len(object_ids)] = batch_pixel
        pfinal[begin : begin + len(object_ids)] = batch_pfinal
        if begin % (args.batch * 20) == 0:
            progress = {"N_features_begin": begin, "N_features_end": begin + len(object_ids)}
            print(json.dumps(progress), flush=True)
    pixel.flush()
    pfinal.flush()
    np.savez(
        args.out / "features.npz",
        object_id=ids,
        pixel84=np.asarray(pixel),
        pfinal514=np.asarray(pfinal),
    )
    report = {
        "status": "N_TARGET_FREE_FEATURES_COMPLETE",
        "objects": len(ids),
        "full_reference": len(ids) == len(reference_ids),
        "feature_names": len(names),
        "input_columns": ["object_id", "image_available"],
        "labels_read": False,
        "N_reference_target_read": False,
        "PHZ_read": False,
        "SPE_read": False,
        "old_N_predictions_read": False,
        "model_sha256": freeze["model_sha256"],
        "calibrator_sha256": freeze["calibrator_sha256"],
        "test_evaluation_audit_sha256": sha256(args.test_audit),
        "inputs": {
            "reference": sha256(args.reference),
            "raw14": sha256(args.raw14),
            "image_index": sha256(args.image_index),
            "state": sha256(args.state),
            "normalizers": sha256(args.processed / "metadata/normalizers.json"),
            "band_descriptors": sha256(args.processed / "metadata/band_descriptors.npy"),
        },
        "outputs": {"features.npz": sha256(args.out / "features.npz")},
        "source_sha256": {
            name: sha256(Path(__file__).with_name(name))
            for name in (
                "n_inference.py",
                "n_runtime.py",
                "images.py",
                "pixel_features.py",
                "build_n_features.py",
            )
        },
        "gpu_reserved_peak_bytes": int(torch.cuda.max_memory_reserved())
        if args.device == "cuda"
        else 0,
        "seconds": time.monotonic() - started,
    }
    (args.out / "complete.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
