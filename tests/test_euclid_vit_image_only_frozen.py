from __future__ import annotations

from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

from lib.models.artifact_registry import model_file, read_release_manifest
from photoz.models.nn.euclid_clip import BinNet
from photoz.models.nn.euclid_vit import ImageOnlyViT, ViTImageOnlyBinNet
from photoz.training.euclid_clip_finetune import load_config, load_finetuned

MODEL_ID = "euclid_q1/vit_image_only"
RELEASE = "v1"
SEEDS = tuple(range(20261025, 20261031))


class FrozenViTImageOnlyTests(TestCase):
    def test_table_inputs_cannot_change_predictions(self) -> None:
        torch.manual_seed(19)
        model = ViTImageOnlyBinNet().eval()
        rng = np.random.default_rng(19)
        image = torch.as_tensor(rng.normal(size=(2, 12, 64, 64)).astype(np.float32))
        image[:, 8:] = 1.0
        kwargs = {
            "image": image,
            "image_available": torch.ones(2, dtype=torch.bool),
            "table_values": torch.randn(2, 14, 2),
            "table_mask": torch.ones(2, 14, dtype=torch.bool),
            "table_descriptor": torch.randn(14, 18),
            "table_available": torch.ones(2, dtype=torch.bool),
        }
        changed = dict(kwargs)
        changed["table_values"] = torch.full_like(kwargs["table_values"], 1000.0)
        changed["table_mask"] = torch.zeros_like(kwargs["table_mask"])
        changed["table_descriptor"] = torch.full_like(kwargs["table_descriptor"], -1000.0)
        changed["table_available"] = torch.zeros_like(kwargs["table_available"])
        with torch.no_grad():
            original = model(**kwargs)
            actual = model(**changed)
        self.assertEqual(original.shape, (2, 200))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 3_004_040)
        torch.testing.assert_close(actual, original, rtol=0.0, atol=0.0)

    def test_release_states_load_through_the_existing_loader(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE)
        self.assertEqual(manifest.input.class_names, [])
        for seed in SEEDS:
            with model_file(MODEL_ID, RELEASE, f"weights_{seed}") as path:
                model = load_finetuned(path, torch.device("cpu"), architecture="vit_image_only")
            self.assertIsInstance(model, ImageOnlyViT)
            self.assertIsInstance(model, BinNet)
            self.assertFalse(model.training)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 3_004_040)

    def test_config_selects_vit_and_registry(self) -> None:
        cfg = load_config(Path("configs/nn/euclid_vit_image_only.yaml"))
        assert cfg.inference is not None
        self.assertEqual(cfg.inference.architecture, "vit_image_only")
        self.assertEqual(cfg.inference.model_id, MODEL_ID)
        self.assertEqual(cfg.inference.release, RELEASE)
        self.assertEqual(cfg.inference.seeds, list(SEEDS))


if __name__ == "__main__":
    from unittest import main

    main()
