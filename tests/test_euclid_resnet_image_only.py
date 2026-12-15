from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
import yaml

from lib.models.artifact_registry import model_file, read_release_manifest
from photoz.methods.euclid_clip import load_inference_model, save_ensemble_predictions
from photoz.models.nn.euclid_clip import BinNet, ImageOnlyBinNet, ITNetwork
from photoz.training.euclid_clip_finetune import InferenceConfig, load_config, load_finetuned

MODEL_ID = "euclid_q1/resnet_image_only"
RELEASE = "v1"
SEEDS = tuple(range(20261025, 20261031))


def images(count: int = 2) -> torch.Tensor:
    rng = np.random.default_rng(19)
    image = torch.as_tensor(rng.normal(size=(count, 12, 64, 64)).astype(np.float32))
    image[:, 8:] = 1.0
    return image


class ImageOnlyBinNetTests(TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = ImageOnlyBinNet(ITNetwork()).eval()
        self.kwargs = {
            "image": images(),
            "image_available": torch.ones(2, dtype=torch.bool),
            "table_values": torch.randn(2, 14, 2),
            "table_mask": torch.ones(2, 14, dtype=torch.bool),
            "table_descriptor": torch.randn(14, 18),
            "table_available": torch.ones(2, dtype=torch.bool),
        }

    def test_output_has_200_bins_and_only_image_parameters(self) -> None:
        with torch.no_grad():
            output = self.model(**self.kwargs)
        self.assertEqual(output.shape, (2, 200))
        self.assertEqual(self.model.head[0].in_features, 257)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 2_922_376)
        self.assertFalse(any("table" in name for name, _ in self.model.named_parameters()))

    def test_table_inputs_cannot_change_predictions(self) -> None:
        changed = dict(self.kwargs)
        changed["table_values"] = torch.full_like(self.kwargs["table_values"], 1000.0)
        changed["table_mask"] = torch.zeros_like(self.kwargs["table_mask"])
        changed["table_descriptor"] = torch.full_like(self.kwargs["table_descriptor"], -1000.0)
        changed["table_available"] = torch.zeros_like(self.kwargs["table_available"])
        with torch.no_grad():
            original = self.model(**self.kwargs)
            actual = self.model(**changed)
        torch.testing.assert_close(actual, original, rtol=0.0, atol=0.0)

    def test_release_states_load_through_the_existing_loader(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE)
        self.assertEqual(manifest.input.class_names, [])
        for seed in SEEDS:
            with model_file(MODEL_ID, RELEASE, f"weights_{seed}") as path:
                model = load_finetuned(path, torch.device("cpu"), architecture="resnet_image_only")
            self.assertIsInstance(model, ImageOnlyBinNet)
            self.assertIsInstance(model, BinNet)
            self.assertFalse(model.training)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 2_922_376)

    def test_registry_entrypoint_rejects_corrupted_artifact(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(
                Path("models/euclid_q1/resnet_image_only/v1"),
                root / "euclid_q1/resnet_image_only/v1",
            )
            corrupted = root / "euclid_q1/resnet_image_only/v1/ResNetImageRandom_20261025_state.pt"
            corrupted.write_bytes(b"x" * corrupted.stat().st_size)
            section = InferenceConfig(
                out_dir=root / "predictions",
                architecture="resnet_image_only",
                model_id=MODEL_ID,
                release=RELEASE,
            )
            with patch("photoz.training.euclid_clip_finetune.torch.load") as load:
                with self.assertRaisesRegex(ValueError, "digest"):
                    load_inference_model(
                        section,
                        "ResNetImageRandom",
                        20261025,
                        Path("unused"),
                        torch.device("cpu"),
                        root=root,
                    )
                load.assert_not_called()

    def test_registry_loader_rejects_incompatible_torch(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE)
        with model_file(MODEL_ID, RELEASE, "weights_20261025") as path:
            with (
                patch(
                    "lib.models.artifact_registry.importlib.metadata.version",
                    return_value="0.0",
                ),
                patch("photoz.training.euclid_clip_finetune.torch.load") as load,
            ):
                with self.assertRaisesRegex(ValueError, "torch 2.10.0"):
                    load_finetuned(
                        path,
                        torch.device("cpu"),
                        architecture="resnet_image_only",
                        environment=manifest.environment,
                    )
                load.assert_not_called()

    def test_ensemble_output_is_mean_of_six_seed_medians(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            expected = []
            for index, seed in enumerate(SEEDS):
                values = np.array([0.1 * (index + 1), 0.2 * (index + 1)])
                expected.append(values)
                np.savez(
                    root / f"ResNetImageRandom_{seed}_pred.npz",
                    valid_object_id=np.array([10, 20], dtype=np.int64),
                    valid_base=np.zeros(2),
                    valid_mu=np.log1p(values),
                    valid_s=np.zeros(2),
                )
            path = save_ensemble_predictions(root, "ResNetImageRandom", SEEDS)
            with np.load(path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["valid_object_id"], [10, 20])
                np.testing.assert_allclose(
                    saved["valid_z"], np.mean(expected, axis=0), atol=0, rtol=0
                )

    def test_config_selects_the_existing_image_only_architecture(self) -> None:
        path = Path("configs/nn/euclid_resnet_image_only.yaml")
        raw = yaml.safe_load(path.read_text())
        self.assertEqual(raw["inference"]["architecture"], "resnet_image_only")
        cfg = load_config(path)
        assert cfg.inference is not None
        self.assertEqual(cfg.inference.architecture, "resnet_image_only")
        self.assertIsNone(cfg.clip_state)
        self.assertEqual(cfg.inference.seeds, list(SEEDS))
        default = InferenceConfig(out_dir=Path("runs/default"))
        self.assertEqual(default.architecture, "p_final")


if __name__ == "__main__":
    from unittest import main

    main()
