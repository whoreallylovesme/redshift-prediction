from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import call, patch

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import yaml
from pydantic import ValidationError

from lib.dataloaders.euclid_q1_processed import EuclidQ1Dataset
from photoz.models.nn.euclid_clip import EDGES, bin_summary
from photoz.training.euclid_clip_recipe import reset_rng
from photoz.training.vit_image_only import (
    VitImageOnlyRecipe,
    export_reference,
    load_frozen_state,
    load_recipe,
    run_method,
)

type Array = npt.NDArray[np.generic]


def write_split(
    root: Path,
    name: str,
    object_ids: npt.NDArray[np.int64],
    z_reference: npt.NDArray[np.float64] | None,
    rng: np.random.Generator,
) -> dict[str, object]:
    arrays_dir = root / "splits" / name / "arrays"
    arrays_dir.mkdir(parents=True)
    images_dir = root / "images" / name
    images_dir.mkdir(parents=True)
    available = np.ones(len(object_ids), dtype=np.bool_)
    arrays: dict[str, Array] = {
        "object_id": object_ids,
        "image_available": available,
        "shard": np.zeros(len(object_ids), dtype=np.int64),
        "row_in_shard": np.arange(len(object_ids), dtype=np.int64),
    }
    if z_reference is not None:
        arrays["z_reference"] = z_reference
    paths: dict[str, str] = {}
    for column, values in arrays.items():
        path = arrays_dir / f"{column}.npy"
        np.save(path, values, allow_pickle=False)
        paths[column] = path.relative_to(root).as_posix()
    index = np.empty(len(object_ids), dtype=[("object_id", "<i8"), ("row", "<i8")])
    order = np.argsort(object_ids, kind="stable")
    index["object_id"] = object_ids[order]
    index["row"] = order
    np.save(root / "splits" / name / "id_index.npy", index, allow_pickle=False)
    image_path = images_dir / "shard_0000.npy"
    images = np.lib.format.open_memmap(
        image_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(object_ids), 12, 64, 64),
    )
    images[:, :8] = rng.normal(0.0, 0.1, size=(len(object_ids), 8, 64, 64))
    images[:, 8:12] = 1.0
    images.flush()
    shards = [
        {
            "path": image_path.relative_to(root).as_posix(),
            "format": "npy",
            "dtype": images.dtype.str,
            "shape": list(images.shape),
            "offset": images.offset,
        }
    ]
    shards_path = root / "splits" / name / "shards.json"
    shards_path.write_text(json.dumps(shards), encoding="utf-8")
    del images
    return {
        "rows": len(object_ids),
        "default_columns": list(arrays),
        "arrays": paths,
        "image_dtype": "<f4",
        "shards": shards_path.relative_to(root).as_posix(),
    }


def write_release(
    root: Path,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    train_ids = np.array([103, 101, 104, 102], dtype=np.int64)
    val_ids = np.array([202, 201], dtype=np.int64)
    north_ids = np.array([303, 301, 302, 999], dtype=np.int64)
    train_z = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    val_z = np.array([0.5, 0.6], dtype=np.float64)
    rng = np.random.default_rng(81)
    splits = {
        "train": write_split(root, "train", train_ids, train_z, rng),
        "valid": write_split(root, "valid", val_ids, val_z, rng),
        "test_n": write_split(root, "test_n", north_ids, None, rng),
    }
    manifest = {
        "version": "tiny-synthetic",
        "image_shape": [12, 64, 64],
        "splits": splits,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return train_ids, val_ids, val_z


def write_inputs(
    root: Path,
    *,
    train_ids: npt.NDArray[np.int64] | None = None,
    val_ids: npt.NDArray[np.int64] | None = None,
    val_z: npt.NDArray[np.float64] | None = None,
    roster_columns: bool = True,
) -> None:
    release = root / "release"
    release.mkdir()
    original_train, original_val, original_z = write_release(release)
    np.savez(
        root / "split.npz",
        train_ids=original_train if train_ids is None else train_ids,
        val_ids=original_val if val_ids is None else val_ids,
        val_z=original_z if val_z is None else val_z,
    )
    roster = pd.DataFrame(
        {
            "object_id": np.array([303, 201, 301, 202, 302], dtype=np.int64),
            "split": np.array(["N", "FS", "N", "FS", "N"]),
        }
    )
    if roster_columns:
        roster["z"] = np.array([0.7, 0.6, 0.8, 0.5, 0.9])
        roster["tile"] = np.array([13, 11, 13, 11, 13], dtype=np.int64)
    roster.to_parquet(root / "roster.parquet", index=False)


def write_recipe(root: Path, *, seeds: list[int] | None = None) -> Path:
    path = root / "recipe.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "release_root": "release",
                "historical_split": "split.npz",
                "evaluation_roster": "roster.parquet",
                "seeds": [11, 22] if seeds is None else seeds,
                "tag": "tiny",
                "epochs": 1,
                "batch": 2,
                "lr": 0.0003,
                "wd": 0.0001,
                "warmup": 5,
                "gradclip": 5.0,
                "z_reweight": 0.5,
                "eval_every": 5,
                "num_threads": 1,
                "memory_fraction": 0.2,
                "device": "cpu",
                "expected_counts": {"train": 4, "zval": 2, "FS": 2, "N": 3, "total": 5},
            }
        ),
        encoding="utf-8",
    )
    return path


class VitImageOnlyTrainingTest(TestCase):
    def test_recipe_defaults_and_count_validation(self) -> None:
        paths = {
            "release_root": Path("processed_5m_v1"),
            "historical_split": Path("zval_split.npz"),
            "evaluation_roster": Path("joined_predictions.parquet"),
        }
        recipe = VitImageOnlyRecipe.model_validate(paths)
        self.assertEqual(recipe.seeds, list(range(20261025, 20261031)))
        self.assertEqual(recipe.epochs, 40)
        self.assertEqual(recipe.batch, 128)
        self.assertEqual(recipe.device, "cuda")
        self.assertEqual(recipe.expected_counts.total, 44903)
        with self.assertRaises(ValidationError):
            VitImageOnlyRecipe.model_validate(
                {
                    **paths,
                    "expected_counts": {"train": 4, "zval": 2, "FS": 2, "N": 3, "total": 6},
                }
            )
        with self.assertRaises(ValidationError):
            VitImageOnlyRecipe.model_validate({**paths, "seeds": [1, 1]})
        production_names = VitImageOnlyRecipe.model_validate(
            {
                **paths,
                "batch_size": 64,
                "weight_decay": 0.001,
                "warmup_epochs": 3,
                "gradient_clip": 2.0,
            }
        )
        self.assertEqual(production_names.batch, 64)
        self.assertEqual(production_names.wd, 0.001)
        self.assertEqual(production_names.warmup, 3)
        self.assertEqual(production_names.gradclip, 2.0)

    def test_pipeline_paths_resolve_from_working_directory(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            write_inputs(root)
            source = yaml.safe_load(write_recipe(root).read_text(encoding="utf-8"))
            for key, filename in (
                ("release_root", "release"),
                ("historical_split", "split.npz"),
                ("evaluation_roster", "roster.parquet"),
            ):
                source[key] = os.path.relpath(root / filename, Path.cwd())
            resolved = root / "config_snapshot" / "resolved"
            resolved.mkdir(parents=True)
            config = resolved / "method.yaml"
            config.write_text(yaml.safe_dump(source), encoding="utf-8")
            recipe = load_recipe(config)
            self.assertEqual(recipe.release_root, root / "release")
            self.assertEqual(recipe.historical_split, root / "split.npz")
            self.assertEqual(recipe.evaluation_roster, root / "roster.parquet")

    def test_exact_split_order_ids_and_labels_are_enforced(self) -> None:
        cases = (
            ("train_ids", np.array([101, 103, 104, 102], dtype=np.int64), "train IDs/order"),
            ("val_ids", np.array([202, 999], dtype=np.int64), "999"),
            ("val_z", np.array([0.5, 0.65], dtype=np.float64), "val_z"),
        )
        for field, replacement, message in cases:
            with self.subTest(field=field), TemporaryDirectory() as directory:
                root = Path(directory)
                write_inputs(root)
                with np.load(root / "split.npz", allow_pickle=False) as split:
                    arrays = {name: split[name] for name in split.files}
                arrays[field] = replacement
                np.savez(root / "split.npz", **arrays)
                recipe = write_recipe(root)
                with self.assertRaisesRegex((ValueError, KeyError), message):
                    run_method(recipe, root / "out")

    def test_missing_prediction_closure_forbids_reference_export(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_inputs(root, roster_columns=False)
            config = write_recipe(root)
            recipe = load_recipe(config)
            out = root / "out"
            out.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "prediction_complete"):
                export_reference(recipe, out)
            self.assertFalse((out / "predictions.parquet").exists())

    def test_end_to_end_final_states_frozen_ensemble_and_parquet(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_inputs(root)
            config = write_recipe(root)
            out = root / "out"
            result = run_method(config, out)
            self.assertEqual(result, out / "predictions.parquet")
            training = json.loads((out / "training_complete.json").read_text())
            prediction = json.loads((out / "prediction_complete.json").read_text())
            provenance = json.loads((out / "provenance.json").read_text())
            self.assertFalse(training["north_reference_read"])
            self.assertFalse(prediction["north_reference_read"])
            self.assertEqual(training["last_epoch"], 1)
            self.assertEqual(training["parameter_count"], 3_004_040)
            self.assertEqual(provenance["input_modalities"], ["image"])
            self.assertEqual(
                provenance["reference_read"], "evaluation_export_after_frozen_prediction"
            )
            for seed in (11, 22):
                state = out / f"tiny_{seed}_state.pt"
                self.assertTrue(state.is_file())
                history = json.loads((out / f"tiny_{seed}_history.json").read_text())
                meta = json.loads((out / f"tiny_{seed}_meta.json").read_text())
                self.assertEqual(history[-1]["epoch"], 1)
                self.assertIn("valid", history[-1])
                self.assertEqual(meta["last_epoch"], 1)
                model = load_frozen_state(state, torch.device("cpu"))
                self.assertEqual(sum(p.numel() for p in model.parameters()), 3_004_040)
            with np.load(out / "predictions.npz", allow_pickle=False) as saved:
                probabilities = saved["seed_probabilities"]
                medians = saved["seed_medians_z"]
                np.testing.assert_array_equal(
                    saved["object_id"], [303, 201, 301, 202, 302], strict=True
                )
                self.assertEqual(probabilities.shape, (2, 5, 200))
                self.assertEqual(probabilities.dtype, np.dtype(np.float32))
                self.assertEqual(medians.shape, (2, 5))
                self.assertTrue(np.isfinite(probabilities).all())
                self.assertTrue((probabilities >= 0).all())
                np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, atol=1e-6)
                np.testing.assert_allclose(
                    saved["point_z"], medians.mean(axis=0), rtol=0, atol=1e-12
                )
                np.testing.assert_allclose(
                    saved["ensemble_pdf"], probabilities.mean(axis=0), atol=1e-7
                )
                np.testing.assert_allclose(saved["ensemble_pdf"].sum(axis=-1), 1.0, atol=1e-6)
                np.testing.assert_array_equal(saved["edges"], EDGES, strict=True)
                expected_point = saved["point_z"]
            frame = pd.read_parquet(result)
            self.assertEqual(list(frame.columns), ["object_id", "split", "z", "tile", "y_pred"])
            np.testing.assert_array_equal(frame["object_id"], [303, 201, 301, 202, 302])
            np.testing.assert_allclose(frame["y_pred"], expected_point, rtol=0, atol=1e-12)
            fs_positions = np.flatnonzero(frame["split"].to_numpy() == "FS")
            fs_ids = frame["object_id"].to_numpy(np.int64)[fs_positions]
            valid = EuclidQ1Dataset(
                root / "release", "valid", columns=("object_id", "image_available")
            )
            try:
                values = valid.batch(valid.rows_for_ids(fs_ids))
                image = torch.from_numpy(values["image"])
                available = torch.from_numpy(values["image_available"])
                for seed_index, seed in enumerate((11, 22)):
                    model = load_frozen_state(out / f"tiny_{seed}_state.pt", torch.device("cpu"))
                    with torch.inference_mode():
                        direct_pdf = torch.softmax(model(image, available).float(), dim=1).numpy()
                    np.testing.assert_allclose(
                        probabilities[seed_index, fs_positions], direct_pdf, rtol=0, atol=1e-7
                    )
                    saved_median = np.expm1(
                        bin_summary(probabilities[seed_index, fs_positions])[0]
                    )
                    np.testing.assert_allclose(
                        medians[seed_index, fs_positions], saved_median, rtol=0, atol=1e-12
                    )
            finally:
                valid.close()
            broken = root / "broken.pt"
            state = torch.load(out / "tiny_11_state.pt", weights_only=True)
            state["unexpected"] = torch.tensor(1.0)
            torch.save(state, broken)
            with self.assertRaises(RuntimeError):
                load_frozen_state(broken, torch.device("cpu"))

    def test_initialization_uses_pfinal_seed_offsets(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_inputs(root)
            config = write_recipe(root, seeds=[11])
            with patch("photoz.training.vit_image_only.reset_rng", wraps=reset_rng) as seeded:
                run_method(config, root / "out")
            self.assertEqual(seeded.call_args_list[:2], [call(9011), call(3011)])

    def test_existing_final_output_fails_before_training(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_inputs(root)
            config = write_recipe(root)
            out = root / "out"
            out.mkdir()
            (out / "predictions.parquet").write_bytes(b"occupied")
            with self.assertRaisesRegex(FileExistsError, "predictions.parquet"):
                run_method(config, out)


if __name__ == "__main__":
    from unittest import main

    main()
