from __future__ import annotations

from pathlib import Path
from unittest import TestCase

import torch

from lib.models.artifact_registry import model_file, read_release_manifest
from photoz.training.vit_image_only import load_frozen_state

ROOT = Path("models")
MODEL_ID = "euclid_q1/vit_depth4"
RELEASE = "v1"


class ViTDepth4ReleaseTests(TestCase):
    def test_canonical_manifest_and_artifact_integrity(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE, root=ROOT)
        self.assertEqual(manifest.format_version, 1)
        self.assertEqual(manifest.loader, "pytorch_state_dict")
        self.assertEqual(
            manifest.config["architecture"], "photoz.models.nn.euclid_vit.ImageOnlyViT(depth=4)"
        )
        self.assertEqual(manifest.config["parameters_per_member"], 2_114_312)
        self.assertEqual(manifest.config["state_keys_per_member"], 62)
        self.assertEqual(manifest.input.class_names, ["log1p(z) PDF"])
        self.assertEqual(len(manifest.weight_roles), 6)
        self.assertEqual(
            manifest.config["total_weight_bytes"],
            sum(manifest.artifacts[role].bytes for role in manifest.weight_roles),
        )
        for role in manifest.weight_roles:
            with model_file(MODEL_ID, RELEASE, role, root=ROOT) as path:
                self.assertTrue(path.is_file())
        with model_file(MODEL_ID, RELEASE, "normalizers", root=ROOT) as path:
            self.assertTrue(path.is_file())

    def test_every_member_strictly_loads_and_predicts_pdf(self) -> None:
        manifest = read_release_manifest(MODEL_ID, RELEASE, root=ROOT)
        image = torch.randn(1, 12, 64, 64, generator=torch.Generator().manual_seed(19))
        image[:, 8:12] = 1.0
        available = torch.ones(1, dtype=torch.bool)
        for role in manifest.weight_roles:
            with self.subTest(role=role), model_file(MODEL_ID, RELEASE, role, root=ROOT) as path:
                model = load_frozen_state(
                    path,
                    torch.device("cpu"),
                    architecture="vit",
                    depth=4,
                )
                self.assertEqual(sum(p.numel() for p in model.parameters()), 2_114_312)
                self.assertFalse(model.training)
                with torch.inference_mode():
                    probability = torch.softmax(model(image, available).float(), dim=1)
                self.assertEqual(probability.shape, (1, 200))
                self.assertTrue(torch.isfinite(probability).all())
                torch.testing.assert_close(probability.sum(dim=1), torch.ones(1))
