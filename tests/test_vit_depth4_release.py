from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest import TestCase

import torch

from photoz.training.vit_image_only import load_frozen_state

ROOT = Path("models/euclid_q1/vit_depth4/v1")


class ViTDepth4ReleaseTests(TestCase):
    def test_manifest_weights_and_normalizer_match(self) -> None:
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["format_version"], 1)
        self.assertEqual(
            manifest["architecture"], "photoz.models.nn.euclid_vit.ImageOnlyViT(depth=4)"
        )
        self.assertEqual(manifest["parameters_per_member"], 2_114_312)
        self.assertEqual(manifest["state_keys_per_member"], 62)
        self.assertEqual(len(manifest["members"]), 6)
        self.assertEqual(
            manifest["total_weight_bytes"],
            sum(member["bytes"] for member in manifest["members"]),
        )
        for member in manifest["members"]:
            path = ROOT / member["file"]
            payload = path.read_bytes()
            self.assertEqual(len(payload), member["bytes"])
            self.assertEqual(hashlib.sha256(payload).hexdigest(), member["sha256"])
        normalizer = manifest["preprocessing"]["normalizers"]
        payload = (ROOT / normalizer["file"]).read_bytes()
        self.assertEqual(len(payload), normalizer["bytes"])
        self.assertEqual(hashlib.sha256(payload).hexdigest(), normalizer["sha256"])

    def test_every_member_strictly_loads_and_predicts_pdf(self) -> None:
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        image = torch.randn(1, 12, 64, 64, generator=torch.Generator().manual_seed(19))
        image[:, 8:12] = 1.0
        available = torch.ones(1, dtype=torch.bool)
        for member in manifest["members"]:
            with self.subTest(seed=member["seed"]):
                model = load_frozen_state(
                    ROOT / member["file"],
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
