from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import TestCase

import pandas as pd
from pydantic import ValidationError

from lib.config import load_flow
from lib.config.experiment import Experiment, External
from lib.utils.artifacts import verify_artifact_manifest
from lib.workflow.experiment import finalize_artifacts, required_pair_failures, run
from photoz.training.vit_image_only import VitImageOnlyRecipe


def panel(count: int) -> dict[str, object]:
    return {
        "shared_ids": count,
        "count": count,
        "a": {"mae": 0.1},
        "b": {"mae": 0.2},
        "ci95": {"mae": [-0.1, 0.1]},
    }


def experiment(root: Path, counts: dict[str, int]) -> Experiment:
    return Experiment.model_validate(
        {
            "name": "required pairs",
            "output": root / "runs",
            "cache": False,
            "bootstrap_replicates": 2,
            "methods": {
                name: {
                    "kind": "saved",
                    "predictions": root / f"{name}.parquet",
                    "split": "matched",
                    "report": {
                        "id_column": "object_id",
                        "truth_column": "y_true",
                        "prediction_column": "y_pred",
                        "group_column": "tile",
                        "slices": ["split"],
                    },
                }
                for name in ("vit", "p_final")
            },
            "required_pairs": [
                {"a": "vit", "b": "p_final", "split": "matched", "counts": counts}
            ],
        }
    )


def write_pair_frames(root: Path) -> None:
    frame = pd.DataFrame(
        {
            "object_id": [1, 2, 3, 4],
            "split": ["FS", "FS", "N", "N"],
            "y_true": [0.1, 0.2, 0.3, 0.4],
            "y_pred": [0.1, 0.21, 0.29, 0.42],
            "tile": [1, 2, 1, 2],
        }
    )
    frame.to_parquet(root / "vit.parquet", index=False)
    frame.to_parquet(root / "p_final.parquet", index=False)


class RequiredPairContractTests(TestCase):
    def test_missing_short_and_complete_required_panels(self) -> None:
        with TemporaryDirectory() as directory:
            config = experiment(Path(directory), {"split = FS": 1, "split = N": 2})
            report: dict[str, Any] = {
                "pairs": [
                    {
                        "a": "vit",
                        "b": "p_final",
                        "split": "matched",
                        "slices": {"split = FS": panel(1)},
                    }
                ]
            }
            errors = required_pair_failures(config, report)
            self.assertEqual(len(errors), 1)
            self.assertIn("split = N", errors[0])
            report["pairs"][0]["slices"]["split = N"] = panel(1)
            self.assertTrue(required_pair_failures(config, report))
            report["pairs"][0]["slices"]["split = N"] = panel(2)
            self.assertEqual(required_pair_failures(config, report), [])

    def test_reversed_required_pair_orientation_is_accepted(self) -> None:
        with TemporaryDirectory() as directory:
            config = experiment(Path(directory), {"split = FS": 1})
            config.required_pairs[0] = config.required_pairs[0].model_copy(
                update={"a": "p_final", "b": "vit"}
            )
            report: dict[str, Any] = {
                "pairs": [
                    {
                        "a": "vit",
                        "b": "p_final",
                        "split": "matched",
                        "slices": {"split = FS": panel(1)},
                    }
                ]
            }
            self.assertEqual(required_pair_failures(config, report), [])

    def test_flow_accepts_a_complete_required_pair(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_pair_frames(root)
            result = run(experiment(root, {"split = FS": 2, "split = N": 2}))
            report = json.loads((result / "report-data.json").read_text(encoding="utf-8"))
            pair = report["pairs"][0]
            self.assertEqual(pair["slices"]["split = FS"]["count"], 2)
            self.assertEqual(pair["slices"]["split = N"]["count"], 2)
            self.assertTrue((result / "report.html").is_file())

    def test_flow_fails_instead_of_accepting_a_short_required_pair(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_pair_frames(root)
            config = experiment(root, {"split = FS": 2, "split = N": 3})
            with self.assertRaisesRegex(RuntimeError, "expected 3 shared evaluated IDs"):
                run(config)
            self.assertTrue(list((root / "runs").glob("*/report-data.json")))


class RequiredArtifactContractTests(TestCase):
    def test_required_artifacts_are_safe_present_and_manifest_verified(self) -> None:
        with self.assertRaises(ValidationError):
            External.model_validate(
                {
                    "kind": "external",
                    "model": "example:predict",
                    "required_artifacts": ["../state.pt"],
                }
            )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "flow" / "methods" / "vit"
            out.mkdir(parents=True)
            predictions = out / "predictions.parquet"
            pd.DataFrame({"object_id": [1], "y_pred": [0.1]}).to_parquet(
                predictions, index=False
            )
            (out / "provenance.json").write_text("{}\n", encoding="utf-8")
            config = Experiment.model_validate(
                {
                    "name": "required artifacts",
                    "output": root / "flow",
                    "methods": {
                        "vit": {
                            "kind": "external",
                            "model": "example:predict",
                            "required_artifacts": ["training_complete.json", "state.pt"],
                        }
                    },
                }
            )
            records = [
                {"name": "vit", "status": "completed", "predictions": str(predictions)}
            ]
            with self.assertRaisesRegex(FileNotFoundError, "training_complete.json"):
                finalize_artifacts(config, root / "flow", {}, "a" * 64, records)
            (out / "training_complete.json").write_text("{}\n", encoding="utf-8")
            (out / "state.pt").write_bytes(b"state")
            finalize_artifacts(config, root / "flow", {}, "a" * 64, records)
            manifest = verify_artifact_manifest(out)
            names = {entry.path for entry in manifest.files}
            self.assertTrue(
                {"training_complete.json", "state.pt", "provenance.json", "predictions.parquet"}
                <= names
            )
            self.assertEqual(
                json.loads((out / "artifact.json").read_text(encoding="utf-8"))["method"],
                "vit",
            )


class ProductionRecipeTests(TestCase):
    def test_recipe_and_required_artifact_roster_match_the_frozen_protocol(self) -> None:
        config = load_flow(Path("examples/configs/euclid_vit_image_only.yaml"), check=True)
        self.assertIsInstance(config, Experiment)
        assert isinstance(config, Experiment)
        method = config.methods["vit_image_only"]
        self.assertIsInstance(method, External)
        assert isinstance(method, External)
        recipe = VitImageOnlyRecipe.model_validate(method.params)
        expected = {
            "training_complete.json",
            "prediction_complete.json",
            "predictions.npz",
            "provenance.json",
            *(
                f"{recipe.tag}_{seed}_{suffix}"
                for seed in recipe.seeds
                for suffix in ("state.pt", "history.json", "meta.json")
            ),
        }
        self.assertEqual(set(method.required_artifacts), expected)
        self.assertEqual(recipe.seeds, list(range(20261025, 20261031)))
        self.assertEqual(config.bootstrap_replicates, 2000)
        self.assertEqual(
            config.required_pairs[0].counts,
            {"split = FS": 1071, "split = N": 43832},
        )
