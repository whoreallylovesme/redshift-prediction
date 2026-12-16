import hashlib
import json
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

from photoz.training.euclid_clip_finetune import load_finetuned


class PfinalNoStarsZ15ArtifactTest(TestCase):
    def test_release_contains_six_verified_loadable_members(self) -> None:
        root = Path("models/euclid_q1/p_final_no_stars_z15")
        manifest = json.loads((root / "manifest.json").read_text())
        self.assertEqual(manifest["name"], "P_final_no_stars_z15")
        self.assertEqual(manifest["ensemble"]["members"], 6)
        self.assertEqual(manifest["training"]["finetune_rows"], 19959)
        self.assertEqual(manifest["training"]["zval_rows"], 922)
        self.assertEqual(manifest["selection"]["zmax"], 1.5)
        self.assertEqual(
            manifest["selection"]["sha256"],
            "bef57d10ea2247f8223d8e3a5a3e1a2f9d0f230bcc3de5f4050dec447e9813e2",
        )
        self.assertEqual(
            [member["seed"] for member in manifest["members"]],
            list(range(20261025, 20261031)),
        )
        total_bytes = 0
        for member in manifest["members"]:
            path = root / member["file"]
            payload = path.read_bytes()
            self.assertEqual(len(payload), member["bytes"])
            self.assertEqual(hashlib.sha256(payload).hexdigest(), member["sha256"])
            model = load_finetuned(path, torch.device("cpu"))
            state = model.state_dict()
            self.assertEqual(len(state), 104)
            self.assertEqual(sum(value.numel() for value in state.values()), 3470473)
            self.assertTrue(all(torch.isfinite(value).all() for value in state.values()))
            total_bytes += len(payload)
        self.assertEqual(total_bytes, manifest["total_weight_bytes"])

        for asset in manifest["preprocessing"].values():
            path = root / asset["file"]
            payload = path.read_bytes()
            self.assertEqual(len(payload), asset["bytes"])
            self.assertEqual(hashlib.sha256(payload).hexdigest(), asset["sha256"])
        descriptor = np.load(root / "table_descriptor.npy", allow_pickle=False)
        self.assertEqual(descriptor.shape, (14, 18))
        self.assertEqual(descriptor.dtype, np.float32)
