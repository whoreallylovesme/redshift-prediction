from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

SPLITS = ("B", "C", "D")
TABULAR_MODELS = ("catboost", "rf", "mlp", "llr", "gam")
IMAGE_MODELS = ("convnext_tiny", "efficientnet_b0", "vit_tiny", "capsnet_6ch")
CLIP_MODELS = ("r_random", "r_clip", "c_random", "c_clip_random")
MODELS = TABULAR_MODELS + IMAGE_MODELS + ("tabpfn", "phosphoros") + CLIP_MODELS
LABELS = {
    "catboost": "CatBoost",
    "rf": "Random Forest",
    "mlp": "MLP",
    "llr": "LLR",
    "gam": "GAM",
    "convnext_tiny": "ConvNeXt-Tiny",
    "efficientnet_b0": "EfficientNet-B0",
    "vit_tiny": "ViT-Tiny",
    "capsnet_6ch": "CapsNet-6ch",
    "tabpfn": "TabPFN",
    "phosphoros": "Phosphoros",
    "r_random": "ResNet6 I+T random",
    "r_clip": "ResNet6 I+T CLIP",
    "c_random": "DeyLatent6 I+T random",
    "c_clip_random": "DeyLatent6 I+T CLIP",
}
PAIRS = (("resnet6", "r_clip", "r_random"), ("dey_latent6", "c_clip_random", "c_random"))


@dataclass(frozen=True)
class Predictions:
    ids: npt.NDArray[np.int64]
    z_spec: npt.NDArray[np.float64]
    z_pred: npt.NDArray[np.float64]
    crps: npt.NDArray[np.float64] | None
    source: Path
    sha256: str

    def align(self, ids: npt.NDArray[np.int64]) -> Predictions:
        positions = pd.Index(self.ids).get_indexer(ids)
        if (positions < 0).any():
            raise ValueError(f"Cannot align {self.source}")
        return Predictions(
            ids=ids,
            z_spec=self.z_spec[positions],
            z_pred=self.z_pred[positions],
            crps=None if self.crps is None else self.crps[positions],
            source=self.source,
            sha256=self.sha256,
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(
    z_spec: npt.NDArray[np.float64],
    z_pred: npt.NDArray[np.float64],
    crps: npt.NDArray[np.float64] | None = None,
) -> dict[str, float | int]:
    truth = np.asarray(z_spec, dtype=np.float64)
    prediction = np.asarray(z_pred, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 1 or not len(truth):
        raise ValueError("Aligned non-empty one-dimensional predictions required")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all() or (truth <= -1).any():
        raise ValueError("Finite predictions and z_spec > -1 required")
    delta = (prediction - truth) / (1.0 + truth)
    bias = float(np.median(delta))
    outlier_n = int(np.count_nonzero(np.abs(delta) >= 0.15))
    result: dict[str, float | int] = {
        "n": len(truth),
        "nmad": 1.4826 * float(np.median(np.abs(delta - bias))),
        "bias": bias,
        "outlier_n": outlier_n,
        "outlier_pct": 100.0 * outlier_n / len(truth),
    }
    if crps is not None:
        values = np.asarray(crps, dtype=np.float64)
        if values.shape != truth.shape or not np.isfinite(values).all():
            raise ValueError("Finite aligned CRPS values required")
        result["crps_log1pz"] = float(np.mean(values))
    return result


def independent_metrics(
    z_spec: npt.NDArray[np.float64], z_pred: npt.NDArray[np.float64]
) -> dict[str, float | int]:
    delta = ((z_pred - z_spec) / (1.0 + z_spec)).tolist()
    bias = statistics.median(delta)
    outlier_n = sum(abs(value) >= 0.15 for value in delta)
    return {
        "n": len(delta),
        "nmad": 1.4826 * statistics.median(abs(value - bias) for value in delta),
        "bias": bias,
        "outlier_n": outlier_n,
        "outlier_pct": 100.0 * outlier_n / len(delta),
    }


def read_predictions(path: Path) -> Predictions:
    digest = sha256_file(path)
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=["object_id", "z_spec", "z_pred"])
        ids = frame.object_id.astype(str).to_numpy(dtype=np.int64)
        truth = frame.z_spec.to_numpy(dtype=np.float64)
        prediction = frame.z_pred.to_numpy(dtype=np.float64)
        crps = None
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            ids = np.asarray(saved["object_id"], dtype=np.int64)
            truth = np.asarray(saved["z_spec"], dtype=np.float64)
            prediction = np.asarray(saved["z_pred"], dtype=np.float64)
            crps = np.asarray(saved["crps_log1pz"], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported predictions format: {path}")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate object_id in {path}")
    metrics(truth, prediction, crps)
    return Predictions(ids, truth, prediction, crps, path, digest)


def prediction_path(root: Path, dataset: str, model: str, split: str) -> Path:
    if model in TABULAR_MODELS:
        return root / "tabular" / "runs" / dataset / model / f"{split}_predictions.parquet"
    if model == "tabpfn":
        return root / "tabpfn" / dataset / f"{split}_predictions.parquet"
    if model == "phosphoros":
        return root / "phosphoros" / dataset / f"{split}_predictions.parquet"
    if model in IMAGE_MODELS:
        if dataset == "teddy":
            attempt = "capsnet6ch" if model == "capsnet_6ch" else model
            base = root / "teddy_images" / "outputs" / attempt
        else:
            attempt = "vit_tiny_native64" if model == "vit_tiny" else model
            base = root / "happy_images" / attempt
        return base / "predictions" / f"{dataset}_{split}.parquet"
    return root / "clip" / dataset / model / "bcd" / f"{split}_pdf.npz"


def load_split(root: Path, dataset: str, split: str) -> dict[str, Predictions]:
    result = {
        model: read_predictions(prediction_path(root, dataset, model, split)) for model in MODELS
    }
    if set(result) != set(MODELS):
        raise ValueError("Incomplete model panel")
    return result


def canonical_reference(
    predictions: Predictions, path: Path
) -> tuple[Predictions, pd.DataFrame, dict[str, Any]]:
    columns = [
        "object_id",
        "mag_r",
        "u-g",
        "g-r",
        "r-i",
        "i-z",
        "z_spec",
        "feat1",
        "feat2",
        "feat3",
        "feat4",
        "feat5",
    ]
    frame = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=columns,
        dtype={"object_id": "string"},
    )
    if frame.empty or not frame.object_id.str.fullmatch(r"[0-9]+").all():
        raise ValueError(f"Invalid canonical catalogue {path}")
    frame = frame.drop_duplicates("object_id", keep="last").reset_index(drop=True)
    truth = frame.z_spec.to_numpy(dtype=np.float64)
    if not np.isfinite(truth).all() or (truth <= -1).any():
        raise ValueError(f"Invalid canonical redshift in {path}")
    positions = pd.Index(frame.object_id).get_indexer(predictions.ids.astype(str))
    if (positions < 0).any():
        raise ValueError(f"Phosphoros IDs are absent from canonical catalogue {path}")
    canonical = truth[positions]
    difference = canonical - predictions.z_spec
    discrepancies = np.abs(difference) > 1e-6
    changed = pd.DataFrame(
        {
            "object_id": predictions.ids[discrepancies],
            "canonical_z_spec": canonical[discrepancies],
            "template_z_spec": predictions.z_spec[discrepancies],
            "abs_difference": np.abs(difference[discrepancies]),
        }
    )
    aligned = Predictions(
        predictions.ids,
        canonical,
        predictions.z_pred,
        predictions.crps,
        predictions.source,
        predictions.sha256,
    )
    return aligned, changed, {
        "rule": "canonical_ml_last_row_wins",
        "path": str(path),
        "sha256": sha256_file(path),
        "n_discrepancies": int(discrepancies.sum()),
        "max_abs_difference": float(np.max(np.abs(difference))),
    }


def common_panel(
    predictions: dict[str, Predictions],
) -> tuple[npt.NDArray[np.int64], dict[str, Predictions], float]:
    common: set[int] | None = None
    for item in predictions.values():
        ids = set(item.ids.tolist())
        common = ids if common is None else common & ids
    if not common:
        raise ValueError("Empty common object_id cohort")
    ordered = np.asarray(sorted(common), dtype=np.int64)
    aligned = {model: item.align(ordered) for model, item in predictions.items()}
    reference = aligned["r_random"].z_spec
    max_z_error = max(float(np.max(np.abs(item.z_spec - reference))) for item in aligned.values())
    if max_z_error > 1e-6:
        raise ValueError(f"z_spec mismatch across model families: {max_z_error}")
    return ordered, aligned, max_z_error


def bootstrap_pair(
    clip: Predictions,
    random: Predictions,
    draws: int,
    seed: int,
    chunk_size: int = 25,
) -> dict[str, Any]:
    if draws <= 0:
        raise ValueError("Bootstrap draws must be positive")
    if not np.array_equal(clip.ids, random.ids) or not np.allclose(
        clip.z_spec, random.z_spec, atol=0, rtol=0
    ):
        raise ValueError("Paired bootstrap requires identical IDs and references")
    if clip.crps is None or random.crps is None:
        raise ValueError("Paired CLIP comparison requires per-object CRPS")
    point_clip = metrics(clip.z_spec, clip.z_pred, clip.crps)
    point_random = metrics(random.z_spec, random.z_pred, random.crps)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[npt.NDArray[np.float64]]] = {"nmad": [], "outlier_pct": [], "crps": []}
    truth = clip.z_spec
    for start in range(0, draws, chunk_size):
        size = min(chunk_size, draws - start)
        indices = rng.integers(0, len(truth), size=(size, len(truth)))
        sampled_truth = truth[indices]
        delta_clip = (clip.z_pred[indices] - sampled_truth) / (1.0 + sampled_truth)
        delta_random = (random.z_pred[indices] - sampled_truth) / (1.0 + sampled_truth)
        center_clip = np.median(delta_clip, axis=1, keepdims=True)
        center_random = np.median(delta_random, axis=1, keepdims=True)
        samples["nmad"].append(
            1.4826
            * (
                np.median(np.abs(delta_clip - center_clip), axis=1)
                - np.median(np.abs(delta_random - center_random), axis=1)
            )
        )
        samples["outlier_pct"].append(
            100.0
            * (
                np.mean(np.abs(delta_clip) >= 0.15, axis=1)
                - np.mean(np.abs(delta_random) >= 0.15, axis=1)
            )
        )
        samples["crps"].append(np.mean(clip.crps[indices] - random.crps[indices], axis=1))
    result: dict[str, Any] = {
        "n": len(truth),
        "draws": draws,
        "seed": seed,
        "resampling": "object_level_iid_pairs",
        "difference": "CLIP_minus_random",
    }
    for key, point_key in (
        ("nmad", "nmad"),
        ("outlier_pct", "outlier_pct"),
        ("crps", "crps_log1pz"),
    ):
        values = np.concatenate(samples[key])
        low, high = np.percentile(values, [2.5, 97.5])
        result[f"delta_{key}"] = float(point_clip[point_key] - point_random[point_key])
        result[f"ci95_{key}_low"] = float(low)
        result[f"ci95_{key}_high"] = float(high)
    return result


def markdown_table(frame: pd.DataFrame) -> str:
    lines = [
        "| Model | N | NMAD | Bias | Outliers, % | CRPS log1p(z) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples(index=False):
        crps = "—" if pd.isna(row.crps_log1pz) else f"{row.crps_log1pz:.6f}"
        lines.append(
            f"| {row.model_label} | {row.n} | {row.nmad:.6f} | {row.bias:+.6f} | "
            f"{row.outlier_pct:.3f} | {crps} |"
        )
    return "\n".join(lines)


def aggregate(
    root: Path, dataset: str, output: Path, draws: int, data_root: Path | None = None
) -> dict[str, Any]:
    if dataset not in ("teddy", "happy"):
        raise ValueError("dataset must be teddy or happy")
    output.mkdir(parents=True, exist_ok=False)
    per_model_rows: list[dict[str, Any]] = []
    common_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    audit: dict[str, Any] = {
        "status": "PASS",
        "dataset": dataset,
        "models": list(MODELS),
        "duplicate_policy": "source runners used last catalogue row wins",
        "metric_definition": (
            "delta=(z_pred-z_spec)/(1+z_spec); "
            "NMAD=1.4826*median(abs(delta-median(delta))); "
            "outlier=abs(delta)>=0.15; bias=median(delta)"
        ),
        "splits": {},
        "reference_policy": "canonical_ml_last_row_wins" if data_root else "source_labels",
        "max_common_metric_abs_error": 0.0,
    }
    tables = [
        f"# {dataset.capitalize()}: свежий rerun на общих object_id",
        "",
        (
            "Обучение только на A; B/C/D — frozen inference. "
            "CLIP: I↔T, 12 SSL + 40 FT, seed 200. CRPS дан в единицах log1p(z)."
            + (
                " Phosphoros: z_spec из ML last row; template z_spec сохранён."
                if data_root is not None
                else ""
            )
        ),
        "",
    ]
    for split_index, split in enumerate(SPLITS):
        raw = load_split(root, dataset, split)
        reference: dict[str, Any] | None = None
        if data_root is not None:
            template = raw["phosphoros"]
            canonical_path = data_root / dataset.capitalize() / f"{dataset}_{split}"
            canonical, changed, reference = canonical_reference(template, canonical_path)
            reference["template_prediction_sha256"] = template.sha256
            raw["phosphoros"] = canonical
            reference_rows.extend(changed.assign(split=split).to_dict("records"))
            pd.DataFrame(
                {
                    "object_id": canonical.ids.astype(str),
                    "z_spec": canonical.z_spec,
                    "z_spec_template": template.z_spec,
                    "z_pred": canonical.z_pred,
                }
            ).to_parquet(output / f"phosphoros_{split}_predictions.parquet", index=False)
        ids, aligned, max_z_error = common_panel(raw)
        split_audit: dict[str, Any] = {
            "common_n": len(ids),
            "common_object_id_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
            "max_z_spec_abs_error": max_z_error,
            "inputs": {
                model: {"path": str(item.source), "sha256": item.sha256, "n": len(item.ids)}
                for model, item in raw.items()
            },
        }
        if reference is not None:
            split_audit["reference_harmonization"] = reference
        for model in MODELS:
            full = metrics(raw[model].z_spec, raw[model].z_pred, raw[model].crps)
            per_model_rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "model": model,
                    "model_label": LABELS[model],
                    **full,
                }
            )
            common = metrics(aligned[model].z_spec, aligned[model].z_pred, aligned[model].crps)
            replay = independent_metrics(aligned[model].z_spec, aligned[model].z_pred)
            for key in ("nmad", "bias", "outlier_pct"):
                error = abs(float(common[key]) - float(replay[key]))
                audit["max_common_metric_abs_error"] = max(
                    audit["max_common_metric_abs_error"], error
                )
                if error > 1e-12:
                    raise ValueError(
                        f"Independent metric mismatch: {dataset}/{split}/{model}/{key}"
                    )
            common_rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "model": model,
                    "model_label": LABELS[model],
                    **common,
                }
            )
        pd.DataFrame({"object_id": ids, "z_spec": aligned["r_random"].z_spec}).to_parquet(
            output / f"common_ids_{split}.parquet", index=False
        )
        for pair_index, (encoder, clip_name, random_name) in enumerate(PAIRS):
            paired = bootstrap_pair(
                aligned[clip_name],
                aligned[random_name],
                draws=draws,
                seed=20261214 + 100 * split_index + pair_index,
            )
            paired_rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "encoder": encoder,
                    "clip_arm": clip_name,
                    "random_arm": random_name,
                    **paired,
                }
            )
        split_audit["paired_comparisons"] = len(PAIRS)
        audit["splits"][split] = split_audit
        tables.extend(
            [
                f"## Split {split}",
                "",
                markdown_table(pd.DataFrame([row for row in common_rows if row["split"] == split])),
                "",
            ]
        )
    per_model = pd.DataFrame(per_model_rows)
    common = pd.DataFrame(common_rows)
    paired = pd.DataFrame(paired_rows)
    per_model.to_csv(output / "per_model_metrics.csv", index=False)
    common.to_csv(output / "presentation_metrics.csv", index=False)
    paired.to_csv(output / "clip_paired_bootstrap.csv", index=False)
    pd.DataFrame(
        reference_rows,
        columns=["split", "object_id", "canonical_z_spec", "template_z_spec", "abs_difference"],
    ).to_csv(output / "reference_discrepancies.csv", index=False)
    (output / "presentation_tables.md").write_text("\n".join(tables), encoding="utf-8")
    audit["reference_discrepancies"] = len(reference_rows)
    audit["per_model_rows"] = len(per_model)
    audit["common_rows"] = len(common)
    audit["paired_rows"] = len(paired)
    audit["bootstrap_draws"] = draws
    (output / "audit.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return audit


def prepare(
    *,
    root: Path | str,
    dataset: str,
    output: Path | str,
    draws: int | str = 2000,
    data_root: Path | str | None = None,
) -> dict[str, Any]:
    canonical_root = Path(data_root) if data_root is not None else None
    return aggregate(Path(root), dataset, Path(output), int(draws), data_root=canonical_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("teddy", "happy"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args()
    result = aggregate(args.root, args.dataset, args.output_dir, args.bootstrap_draws)
    print(
        json.dumps(
            {
                "status": result["status"],
                "rows": result["common_rows"],
                "paired": result["paired_rows"],
            }
        )
    )


if __name__ == "__main__":
    main()
