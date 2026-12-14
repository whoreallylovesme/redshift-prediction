from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator
from torch import Tensor
from torch.nn import functional as F

from lib.dataloaders.common import d4
from lib.dataloaders.euclid_q1_processed import EuclidQ1Dataset
from lib.utils.artifacts import sha256_file
from lib.utils.torch_utils import configure_torch
from lib.utils.utils import check, load_yaml_as, pick_device
from lib.workflow.data import code_version
from photoz.models.nn.euclid_band_vit import BandAwareViT
from photoz.models.nn.euclid_clip import EDGES, bin_summary, soft_target
from photoz.models.nn.euclid_vit import ImageOnlyViT
from photoz.training.euclid_clip_finetune import photoz_metrics, z_weights
from photoz.training.euclid_clip_recipe import reset_rng, schedule_lr, state_copy

PRODUCTION_SEEDS = [20261025, 20261026, 20261027, 20261028, 20261029, 20261030]

type VitModel = ImageOnlyViT | BandAwareViT
type FloatArray = npt.NDArray[np.float64]
type ImageArray = npt.NDArray[np.float32]
type BoolArray = npt.NDArray[np.bool_]
type IdArray = npt.NDArray[np.int64]


class ExpectedCounts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: int = Field(default=21156, gt=0)
    zval: int = Field(default=1071, gt=0)
    FS: int = Field(default=1071, gt=0)
    N: int = Field(default=43832, gt=0)
    total: int = Field(default=44903, gt=0)

    @model_validator(mode="after")
    def consistent(self) -> ExpectedCounts:
        if self.zval != self.FS:
            raise ValueError("zval and FS counts must agree")
        if self.total != self.FS + self.N:
            raise ValueError("total count must equal FS + N")
        return self


class VitImageOnlyRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    release_root: Path
    historical_split: Path
    evaluation_roster: Path
    seeds: list[int] = Field(default_factory=lambda: PRODUCTION_SEEDS.copy(), min_length=1)
    tag: str = Field(default="vit_image_only", pattern=r"^[A-Za-z0-9_-]+$")
    architecture: Literal["vit", "band_vit"] = "vit"
    depth: int = Field(default=6, ge=1)
    epochs: int = Field(default=40, ge=1)
    batch: int = Field(default=128, ge=1, validation_alias=AliasChoices("batch", "batch_size"))
    lr: float = Field(default=3e-4, gt=0)
    wd: float = Field(default=1e-4, ge=0, validation_alias=AliasChoices("wd", "weight_decay"))
    warmup: int = Field(default=5, ge=0, validation_alias=AliasChoices("warmup", "warmup_epochs"))
    gradclip: float = Field(
        default=5.0, gt=0, validation_alias=AliasChoices("gradclip", "gradient_clip")
    )
    z_reweight: float = Field(default=0.5, ge=0)
    eval_every: int = Field(default=5, ge=1)
    num_threads: int = Field(default=4, ge=1)
    memory_fraction: float = Field(default=0.2, gt=0, le=1)
    device: str = "cuda"
    expected_counts: ExpectedCounts = Field(default_factory=ExpectedCounts)

    @field_validator("seeds")
    @classmethod
    def unique_seeds(cls, values: list[int]) -> list[int]:
        if len(set(values)) != len(values) or any(seed < 0 for seed in values):
            raise ValueError("seeds must be unique nonnegative integers")
        return values


@dataclass(frozen=True)
class SplitData:
    object_id: IdArray
    z: FloatArray
    image: ImageArray
    image_available: BoolArray


def build_model(architecture: Literal["vit", "band_vit"] = "vit", depth: int = 6) -> VitModel:
    if architecture == "vit":
        return ImageOnlyViT(depth=depth)
    if architecture == "band_vit":
        return BandAwareViT(depth=depth)
    raise ValueError(f"unsupported architecture: {architecture}")


def _parameter_count(model: VitModel) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _recipe_parameter_count(recipe: VitImageOnlyRecipe) -> int:
    return _parameter_count(build_model(recipe.architecture, recipe.depth))


def _resolve_input(config_path: Path, value: Path) -> Path:
    if value.is_absolute():
        return value
    workspace = Path.cwd() / value
    if workspace.exists():
        return workspace.resolve()
    return (config_path.resolve().parent / value).resolve()


def load_recipe(config_path: Path) -> VitImageOnlyRecipe:
    config_path = Path(config_path)
    recipe = load_yaml_as(config_path, VitImageOnlyRecipe)
    paths = {
        name: _resolve_input(config_path, value)
        for name, value in (
            ("release_root", recipe.release_root),
            ("historical_split", recipe.historical_split),
            ("evaluation_roster", recipe.evaluation_roster),
        )
    }
    return recipe.model_copy(update=paths)


def _read_json(path: Path) -> dict[str, Any]:
    value: Any = json.loads(path.read_text(encoding="utf-8"))
    check(isinstance(value, dict), f"JSON object required: {path}")
    return cast(dict[str, Any], value)


def _write_json(path: Path, value: dict[str, Any] | list[dict[str, Any]]) -> None:
    check(not path.exists(), f"exclusive output: {path}")
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def _id_vector(values: npt.NDArray[Any], name: str) -> IdArray:
    check(values.ndim == 1 and values.dtype.kind in "iu", f"{name} must be integer IDs")
    result = np.asarray(values, dtype=np.int64)
    check(len(np.unique(result)) == len(result), f"{name} must contain unique IDs")
    return result


def _float_vector(values: npt.NDArray[Any], name: str) -> FloatArray:
    check(values.ndim == 1 and values.dtype.kind in "fiu", f"{name} must be numeric")
    result = np.asarray(values, dtype=np.float64)
    check(bool(np.isfinite(result).all()), f"{name} must be finite")
    return result


def _check_images(images: ImageArray) -> None:
    check(images.ndim == 4 and images.shape[1:] == (12, 64, 64), "invalid image shape")
    for start in range(0, len(images), 32):
        check(
            bool(np.isfinite(images[start : start + 32]).all()),
            "release images must be finite",
        )


def _read_release_split(dataset: EuclidQ1Dataset, object_ids: IdArray, name: str) -> SplitData:
    check(len(object_ids) == len(dataset), f"{name} IDs must cover the release split")
    rows = dataset.rows_for_ids(object_ids)
    check(
        np.array_equal(rows, np.arange(len(dataset), dtype=np.int64)),
        f"{name} IDs/order differ from the release",
    )
    values = dataset.batch(rows)
    actual_ids = _id_vector(values["object_id"], f"{name} release IDs")
    check(np.array_equal(actual_ids, object_ids), f"{name} IDs/order differ from the release")
    z = _float_vector(values["z_reference"], f"{name} z_reference")
    available = np.asarray(values["image_available"])
    check(
        available.dtype == np.bool_ and available.shape == object_ids.shape, "invalid availability"
    )
    image = np.asarray(values["image"], dtype=np.float32)
    _check_images(image)
    return SplitData(
        object_id=actual_ids,
        z=z,
        image=image,
        image_available=np.asarray(available, dtype=np.bool_),
    )


def _load_training_data(recipe: VitImageOnlyRecipe) -> tuple[SplitData, SplitData]:
    with np.load(recipe.historical_split, allow_pickle=False) as split:
        train_ids = _id_vector(split["train_ids"], "train_ids")
        val_ids = _id_vector(split["val_ids"], "val_ids")
        val_z = _float_vector(split["val_z"], "val_z")
    counts = recipe.expected_counts
    check(len(train_ids) == counts.train, "historical train count mismatch")
    check(
        len(val_ids) == counts.zval and len(val_z) == len(val_ids), "historical zval count mismatch"
    )
    check(
        not set(train_ids.tolist()) & set(val_ids.tolist()), "train and zval IDs must be disjoint"
    )
    train_dataset = EuclidQ1Dataset(
        recipe.release_root,
        "train",
        columns=("object_id", "z_reference", "image_available"),
    )
    valid_dataset = EuclidQ1Dataset(
        recipe.release_root,
        "valid",
        columns=("object_id", "z_reference", "image_available"),
    )
    try:
        check(len(train_dataset) == counts.train, "release train count mismatch")
        check(len(valid_dataset) == counts.zval, "release valid count mismatch")
        train = _read_release_split(train_dataset, train_ids, "train")
        valid = _read_release_split(valid_dataset, val_ids, "valid")
    finally:
        train_dataset.close()
        valid_dataset.close()
    check(np.array_equal(valid.z, val_z), "val_z differs from release z_reference")
    return train, valid


def _predict_batch(
    model: VitModel,
    images: ImageArray,
    available: BoolArray,
    device: torch.device,
) -> tuple[npt.NDArray[np.float32], FloatArray]:
    image = torch.from_numpy(images).to(device)
    image_available = torch.from_numpy(available).to(device)
    with torch.inference_mode():
        logits: Tensor = model(image, image_available)
        probability = torch.softmax(logits.float(), dim=1).cpu().numpy().astype(np.float32)
    check(
        bool(np.isfinite(probability).all()) and bool((probability >= 0).all()),
        "PDF must be finite and nonnegative",
    )
    median, _ = bin_summary(probability)
    return probability, np.expm1(median)


def _predict_array(
    model: VitModel,
    data: SplitData,
    device: torch.device,
    batch: int,
) -> tuple[npt.NDArray[np.float32], FloatArray]:
    model.eval()
    probabilities = np.empty((len(data.object_id), len(EDGES) - 1), dtype=np.float32)
    medians = np.empty(len(data.object_id), dtype=np.float64)
    for start in range(0, len(data.object_id), batch):
        end = min(start + batch, len(data.object_id))
        probabilities[start:end], medians[start:end] = _predict_batch(
            model, data.image[start:end], data.image_available[start:end], device
        )
    return probabilities, medians


def _evaluate(
    model: VitModel,
    valid: SplitData,
    device: torch.device,
    batch: int,
) -> dict[str, Any]:
    _, medians = _predict_array(model, valid, device, batch)
    return photoz_metrics(valid.z, medians)


def _fit_seed(
    recipe: VitImageOnlyRecipe,
    seed: int,
    train: SplitData,
    valid: SplitData,
    device: torch.device,
    out_dir: Path,
) -> Path:
    reset_rng(seed + 9000)
    model = build_model(recipe.architecture, recipe.depth).to(device)
    parameter_count = _parameter_count(model)
    reset_rng(seed + 3000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.wd)
    generator = torch.Generator(device=device).manual_seed(seed + 4000)
    rng = np.random.default_rng(seed)
    target = torch.from_numpy(soft_target(np.log1p(train.z)))
    weights = torch.from_numpy(z_weights(train.z, recipe.z_reweight).astype(np.float32))
    history: list[dict[str, Any]] = []
    for epoch in range(1, recipe.epochs + 1):
        learning_rate = schedule_lr(epoch, recipe.epochs, base_lr=recipe.lr, warmup=recipe.warmup)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        permutation = rng.permutation(len(train.object_id))
        loss_sum = 0.0
        for start in range(0, len(permutation), recipe.batch):
            selected = permutation[start : start + recipe.batch]
            image = torch.from_numpy(train.image[selected]).to(device)
            available = torch.from_numpy(train.image_available[selected]).to(device)
            codes = torch.randint(8, (len(selected),), generator=generator, device=device)
            image = d4(image, codes)
            soft = target[selected].to(device)
            weight = weights[selected].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(image, available)
            nll = F.cross_entropy(logits.float(), soft, reduction="none")
            loss = (weight * nll).sum() / weight.sum()
            check(bool(torch.isfinite(loss)), "finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), recipe.gradclip, error_if_nonfinite=True
            )
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(selected)
        record: dict[str, Any] = {
            "epoch": epoch,
            "lr": learning_rate,
            "train_nll": loss_sum / len(train.object_id),
        }
        if epoch % recipe.eval_every == 0 or epoch == recipe.epochs:
            record["valid"] = _evaluate(model, valid, device, recipe.batch)
        history.append(record)
    state_path = out_dir / f"{recipe.tag}_{seed}_state.pt"
    check(not state_path.exists(), f"exclusive output: {state_path}")
    torch.save(state_copy(model), state_path)
    _write_json(out_dir / f"{recipe.tag}_{seed}_history.json", history)
    _write_json(
        out_dir / f"{recipe.tag}_{seed}_meta.json",
        {
            "seed": seed,
            "last_epoch": recipe.epochs,
            "parameter_count": parameter_count,
            "counts": recipe.expected_counts.model_dump(mode="json"),
            "recipe": recipe.model_dump(mode="json"),
            "state_sha256": sha256_file(state_path),
            "final_valid": history[-1]["valid"],
        },
    )
    return state_path


def load_frozen_state(
    path: Path,
    device: torch.device,
    *,
    architecture: Literal["vit", "band_vit"] = "vit",
    depth: int = 6,
) -> VitModel:
    model = build_model(architecture, depth)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def _state_paths(recipe: VitImageOnlyRecipe, out_dir: Path) -> list[Path]:
    return [out_dir / f"{recipe.tag}_{seed}_state.pt" for seed in recipe.seeds]


def _state_hashes(paths: list[Path]) -> dict[str, str]:
    return {path.name: sha256_file(path) for path in paths}


def _verify_model_identity(
    recipe: VitImageOnlyRecipe, closure: dict[str, Any], kind: str
) -> None:
    version = closure.get("schema_version")
    if version is None:
        check("architecture" not in closure and "depth" not in closure, f"{kind} legacy schema")
        check(recipe.architecture == "vit", f"{kind} architecture mismatch")
        check(recipe.depth == 6, f"{kind} depth mismatch")
        if "parameter_count" in closure:
            check(closure["parameter_count"] == 3_004_040, f"{kind} parameter count mismatch")
        else:
            check(kind == "prediction closure", f"{kind} parameter count required")
        return
    check(version == 2, f"{kind} schema version mismatch")
    check(
        closure.get("architecture") == recipe.architecture, f"{kind} architecture mismatch"
    )
    check(closure.get("depth") == recipe.depth, f"{kind} depth mismatch")
    check(
        closure.get("parameter_count") == _recipe_parameter_count(recipe),
        f"{kind} parameter count mismatch",
    )


def _verify_training_closure(recipe: VitImageOnlyRecipe, out_dir: Path) -> None:
    path = out_dir / "training_complete.json"
    if not path.is_file():
        raise FileNotFoundError(f"training closure is required: {path}")
    closure = _read_json(path)
    _verify_model_identity(recipe, closure, "training closure")
    check(closure.get("seeds") == recipe.seeds, "training closure seeds mismatch")
    check(closure.get("north_reference_read") is False, "invalid training closure reference flag")
    check(closure.get("state_sha256") == _state_hashes(_state_paths(recipe, out_dir)), "state hash")


def _write_training_closure(
    recipe: VitImageOnlyRecipe,
    config_path: Path,
    out_dir: Path,
    states: list[Path],
) -> None:
    parameter_count = _recipe_parameter_count(recipe)
    _write_json(
        out_dir / "training_complete.json",
        {
            "schema_version": 2,
            "seeds": recipe.seeds,
            "architecture": recipe.architecture,
            "depth": recipe.depth,
            "parameter_count": parameter_count,
            "last_epoch": recipe.epochs,
            "counts": recipe.expected_counts.model_dump(mode="json"),
            "state_sha256": _state_hashes(states),
            "split_sha256": sha256_file(recipe.historical_split),
            "config_sha256": sha256_file(config_path),
            "north_reference_read": False,
        },
    )


def _read_roster_ids(
    recipe: VitImageOnlyRecipe, valid: SplitData
) -> tuple[IdArray, npt.NDArray[np.str_]]:
    roster = pd.read_parquet(recipe.evaluation_roster, columns=["object_id", "split"])
    object_ids = _id_vector(roster["object_id"].to_numpy(), "roster object_id")
    split = np.asarray(roster["split"].to_numpy(), dtype=np.str_)
    check(split.shape == object_ids.shape and set(split.tolist()) <= {"FS", "N"}, "roster split")
    counts = recipe.expected_counts
    check(len(object_ids) == counts.total, "roster total count mismatch")
    check(int(np.count_nonzero(split == "FS")) == counts.FS, "roster FS count mismatch")
    check(int(np.count_nonzero(split == "N")) == counts.N, "roster N count mismatch")
    check(
        set(object_ids[split == "FS"].tolist()) == set(valid.object_id.tolist()),
        "roster FS IDs must match val_ids",
    )
    return object_ids, split


def _ensemble(
    probabilities: npt.NDArray[np.float32], medians: FloatArray
) -> tuple[FloatArray, npt.NDArray[np.float32]]:
    check(
        probabilities.ndim == 3
        and medians.shape == probabilities.shape[:2]
        and probabilities.shape[-1] == len(EDGES) - 1,
        "invalid seed prediction shapes",
    )
    point = np.asarray(medians.mean(axis=0, dtype=np.float64), dtype=np.float64)
    ensemble = probabilities.mean(axis=0, dtype=np.float64).astype(np.float32)
    check(bool(np.isfinite(point).all()), "point predictions must be finite")
    check(
        bool(np.isfinite(ensemble).all()) and bool((ensemble >= 0).all()),
        "ensemble PDF must be finite and nonnegative",
    )
    check(
        bool(np.allclose(probabilities.sum(axis=-1), 1.0, rtol=0, atol=1e-6))
        and bool(np.allclose(ensemble.sum(axis=-1), 1.0, rtol=0, atol=1e-6)),
        "PDF mass must equal one",
    )
    return point, ensemble


def _predict_frozen(
    recipe: VitImageOnlyRecipe,
    out_dir: Path,
    valid: SplitData,
    device: torch.device,
) -> None:
    _verify_training_closure(recipe, out_dir)
    states = _state_paths(recipe, out_dir)
    parameter_count = _recipe_parameter_count(recipe)
    object_ids, split = _read_roster_ids(recipe, valid)
    fs_positions = np.flatnonzero(split == "FS")
    fs_source = pd.Index(valid.object_id).get_indexer(object_ids[fs_positions])
    check(bool((fs_source >= 0).all()), "zval coverage mismatch")
    north_positions = np.flatnonzero(split == "N")
    north_ids = object_ids[north_positions]
    north = EuclidQ1Dataset(
        recipe.release_root,
        "test_n",
        columns=("object_id", "image_available"),
    )
    probabilities = np.empty((len(recipe.seeds), len(object_ids), len(EDGES) - 1), dtype=np.float32)
    medians = np.empty((len(recipe.seeds), len(object_ids)), dtype=np.float64)
    try:
        check(len(north) >= recipe.expected_counts.N, "release test_n coverage mismatch")
        _id_vector(north.array("object_id"), "test_n object_id")
        north_rows = north.rows_for_ids(north_ids)
        for seed_index, state_path in enumerate(states):
            model = load_frozen_state(
                state_path, device, architecture=recipe.architecture, depth=recipe.depth
            )
            fs_pdf, fs_medians = _predict_array(model, valid, device, recipe.batch)
            probabilities[seed_index, fs_positions] = fs_pdf[fs_source]
            medians[seed_index, fs_positions] = fs_medians[fs_source]
            for start in range(0, len(north_ids), recipe.batch):
                end = min(start + recipe.batch, len(north_ids))
                values = north.batch(north_rows[start:end])
                check(
                    np.array_equal(values["object_id"], north_ids[start:end]),
                    "test_n IDs/order mismatch",
                )
                images = np.asarray(values["image"], dtype=np.float32)
                available = np.asarray(values["image_available"], dtype=np.bool_)
                pdf, median = _predict_batch(model, images, available, device)
                positions = north_positions[start:end]
                probabilities[seed_index, positions] = pdf
                medians[seed_index, positions] = median
            del model
    finally:
        north.close()
    point, ensemble = _ensemble(probabilities, medians)
    predictions_path = out_dir / "predictions.npz"
    check(not predictions_path.exists(), f"exclusive output: {predictions_path}")
    np.savez(
        predictions_path,
        object_id=object_ids,
        seed_probabilities=probabilities,
        seed_medians_z=medians,
        point_z=point,
        ensemble_pdf=ensemble,
        edges=EDGES,
    )
    _write_json(
        out_dir / "prediction_complete.json",
        {
            "schema_version": 2,
            "rows": len(object_ids),
            "seeds": recipe.seeds,
            "architecture": recipe.architecture,
            "depth": recipe.depth,
            "parameter_count": parameter_count,
            "prediction_sha256": sha256_file(predictions_path),
            "state_sha256": _state_hashes(states),
            "north_reference_read": False,
        },
    )


def _verify_prediction_closure(recipe: VitImageOnlyRecipe, out_dir: Path) -> None:
    path = out_dir / "prediction_complete.json"
    if not path.is_file():
        raise FileNotFoundError(f"prediction closure is required before reference export: {path}")
    closure = _read_json(path)
    _verify_model_identity(recipe, closure, "prediction closure")
    check(closure.get("seeds") == recipe.seeds, "prediction closure seeds mismatch")
    check(closure.get("rows") == recipe.expected_counts.total, "prediction closure row count")
    check(closure.get("north_reference_read") is False, "invalid prediction closure reference flag")
    prediction_path = out_dir / "predictions.npz"
    check(closure.get("prediction_sha256") == sha256_file(prediction_path), "prediction hash")
    check(closure.get("state_sha256") == _state_hashes(_state_paths(recipe, out_dir)), "state hash")


def export_reference(recipe: VitImageOnlyRecipe, out_dir: Path) -> Path:
    _verify_prediction_closure(recipe, out_dir)
    with np.load(out_dir / "predictions.npz", allow_pickle=False) as predictions:
        object_ids = _id_vector(predictions["object_id"], "prediction object_id")
        point = _float_vector(predictions["point_z"], "point_z")
    roster = pd.read_parquet(recipe.evaluation_roster, columns=["object_id", "split", "z", "tile"])
    check(len(roster) == len(object_ids), "reference and prediction row counts differ")
    prediction_frame = pd.DataFrame({"object_id": object_ids, "y_pred": point})
    frame = roster.merge(
        prediction_frame, on="object_id", how="left", validate="one_to_one", sort=False
    )
    check(np.array_equal(frame["object_id"].to_numpy(), object_ids), "reference join order")
    check(bool(frame["y_pred"].notna().all()), "reference join requires complete predictions")
    output_path = out_dir / "predictions.parquet"
    check(not output_path.exists(), f"exclusive output: {output_path}")
    frame = frame.loc[:, ["object_id", "split", "z", "tile", "y_pred"]]
    frame.to_parquet(output_path, index=False)
    states = _state_paths(recipe, out_dir)
    parameter_count = _recipe_parameter_count(recipe)
    _write_json(
        out_dir / "provenance.json",
        {
            "input_modalities": ["image"],
            "seeds": recipe.seeds,
            "counts": recipe.expected_counts.model_dump(mode="json"),
            "params": recipe.model_dump(mode="json"),
            "parameter_count": parameter_count,
            "source_sha256": code_version(["photoz.training.vit_image_only:run_method"]),
            "state_sha256": _state_hashes(states),
            "prediction_sha256": sha256_file(out_dir / "predictions.npz"),
            "prediction_parquet_sha256": sha256_file(output_path),
            "reference_read": "evaluation_export_after_frozen_prediction",
        },
    )
    return output_path


def _check_exclusive_outputs(recipe: VitImageOnlyRecipe, out_dir: Path) -> None:
    names = [
        "training_complete.json",
        "prediction_complete.json",
        "predictions.npz",
        "predictions.parquet",
        "provenance.json",
    ]
    for seed in recipe.seeds:
        names.extend(
            [
                f"{recipe.tag}_{seed}_state.pt",
                f"{recipe.tag}_{seed}_history.json",
                f"{recipe.tag}_{seed}_meta.json",
            ]
        )
    for name in names:
        path = out_dir / name
        if path.exists():
            raise FileExistsError(f"final output already exists: {path}")


def run_method(config_path: Path, out_dir: Path) -> Path:
    config_path = Path(config_path)
    out_dir = Path(out_dir)
    recipe = load_recipe(config_path)
    _check_exclusive_outputs(recipe, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(recipe.device)
    configure_torch(recipe.num_threads, recipe.memory_fraction, device)
    train, valid = _load_training_data(recipe)
    states = [_fit_seed(recipe, seed, train, valid, device, out_dir) for seed in recipe.seeds]
    del train
    _write_training_closure(recipe, config_path, out_dir, states)
    _predict_frozen(recipe, out_dir, valid, device)
    return export_reference(recipe, out_dir)
