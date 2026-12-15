from pathlib import Path
from unittest import TestCase

from lib.config import load_flow
from lib.config.experiment import Experiment, External, Saved
from photoz.training.vit_image_only import VitImageOnlyRecipe


class VitArchitectureConfigTest(TestCase):
    def test_architecture_recipe_matches_the_frozen_experiment_contract(self) -> None:
        path = Path("examples/configs/euclid_vit_architecture.yaml")
        self.assertTrue(path.is_file(), f"missing architecture recipe: {path}")
        config = load_flow(path, check=True)
        baseline = load_flow(Path("examples/configs/euclid_vit_image_only.yaml"), check=True)
        assert isinstance(config, Experiment)
        assert isinstance(baseline, Experiment)
        baseline_method = baseline.methods["vit_image_only"]
        baseline_p_final = baseline.methods["p_final"]
        assert isinstance(baseline_method, External)
        assert isinstance(baseline_p_final, Saved)

        self.assertEqual(config.output, Path("experiments/euclid_q1_vit_architecture_2026_12_14"))
        self.assertEqual(config.task, "photoz.report:PHOTOZ")
        self.assertEqual(config.workers, 1)
        self.assertEqual(config.threads_per_method, 4)
        self.assertFalse(config.cache)
        self.assertEqual(config.bootstrap_replicates, 2000)
        self.assertEqual(
            set(config.methods), {"vit_depth4", "band_vit4", "vit6", "p_final"}
        )

        expected_seeds = list(range(20261025, 20261031))
        external = {
            "vit_depth4": ("ViTDepth4Random", "vit"),
            "band_vit4": ("BandViT4Random", "band_vit"),
        }
        for name, (tag, architecture) in external.items():
            with self.subTest(method=name):
                method = config.methods[name]
                assert isinstance(method, External)
                self.assertEqual(method.model, "photoz.training.vit_image_only:run_method")
                self.assertEqual(method.resource, "accelerator")
                self.assertEqual(
                    method.params,
                    {
                        **baseline_method.params,
                        "tag": tag,
                        "architecture": architecture,
                        "depth": 4,
                    },
                )
                recipe = VitImageOnlyRecipe.model_validate(method.params)
                self.assertEqual(recipe.tag, tag)
                self.assertEqual(recipe.architecture, architecture)
                self.assertEqual(recipe.depth, 4)
                self.assertEqual(recipe.seeds, expected_seeds)
                self.assertEqual(recipe.epochs, 40)
                expected_artifacts = {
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
                self.assertEqual(set(method.required_artifacts), expected_artifacts)
                self.assertEqual(len(method.required_artifacts), len(expected_artifacts))
                self.assertEqual(method.report.reference, baseline_method.report.reference)

        saved = {
            "vit6": Path(
                "experiments/euclid_q1_vit_image_only_2026_12_14/"
                "6903a451-3b41-4f8d-8dc0-88328d7c6976/methods/vit_image_only/"
                "predictions.parquet"
            ),
            "p_final": baseline_p_final.predictions,
        }
        for name, predictions in saved.items():
            with self.subTest(method=name):
                method = config.methods[name]
                assert isinstance(method, Saved)
                self.assertEqual(method.predictions, predictions)

        for name, method in config.methods.items():
            with self.subTest(report=name):
                prediction_column = "p_final" if name == "p_final" else "y_pred"
                report = method.report.model_dump(mode="json")
                expected_report = {
                    "id_column": "object_id",
                    "prediction_column": prediction_column,
                    "truth_column": "z",
                    "group_column": "tile",
                    "slices": ["split"],
                    "role": "development",
                }
                self.assertEqual(
                    {key: report[key] for key in expected_report}, expected_report
                )
                self.assertEqual(method.split, "matched")

        self.assertEqual(
            [(pair.a, pair.b, pair.split) for pair in config.required_pairs],
            [
                ("vit_depth4", "p_final", "matched"),
                ("band_vit4", "p_final", "matched"),
                ("vit_depth4", "vit6", "matched"),
                ("band_vit4", "vit_depth4", "matched"),
            ],
        )
        for pair in config.required_pairs:
            self.assertEqual(pair.counts, {"split = FS": 1071, "split = N": 43832})
