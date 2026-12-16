from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from teddy_happy_testcase import TeddyHappyTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.dataloaders.teddy_happy_it_clip import read_processed_manifest
from python_sh.build_teddy_clip_manifest import build_manifest


class TeddyClipManifestTests(TeddyHappyTestCase):
    def test_build_manifest_reuses_shared_npy_and_catalog_features(self) -> None:
        data = self.tmp_path / "data"
        catalogs = self.tmp_path / "catalogs"
        data.mkdir()
        catalogs.mkdir()
        splits: list[dict[str, object]] = []
        for split_index, split in enumerate("ABCD"):
            ids = np.asarray(
                [
                    1237645942905110768 + split_index * 10,
                    1237645942905110769 + split_index * 10,
                ]
            )
            images = np.full((2, 6, 112, 112), split_index + 1, dtype=np.float32)
            image_name = f"teddy_{split}_images.npy"
            np.save(data / image_name, images)
            metadata = pd.DataFrame(
                {
                    "object_id": ids,
                    "catalog_row": [0, 1],
                    "split": [split, split],
                    "z_spec": [0.1 + split_index / 10, 0.2 + split_index / 10],
                    "array_index": [0, 1],
                }
            )
            metadata_name = f"teddy_{split}_metadata.parquet"
            metadata.to_parquet(data / metadata_name, index=False)
            catalog_lines = ["# catalog\n"]
            for index, object_id in enumerate(ids):
                z = 0.1 + split_index / 10 + index / 10
                features = [split_index + index + feature / 10 for feature in range(5)]
                catalog_lines.append(
                    f"{object_id} 0 0 0 0 0 {z} " + " ".join(map(str, features)) + " 99\n"
                )
            (catalogs / f"teddy_{split}").write_text("".join(catalog_lines))
            (data / f"teddy_{split}_receipt.json").write_text(
                json.dumps(
                    {
                        "status": "COMPLETE",
                        "rows": 2,
                        "images": image_name,
                        "metadata": metadata_name,
                        "image_sha256": f"{split_index:064x}",
                    }
                )
            )
            splits.append({"split": split, "rows": 2})
        (data / "manifest.json").write_text(json.dumps({"splits": splits}))
        output = self.tmp_path / "processed/teddy/data_manifest.json"

        receipt = build_manifest(data, catalogs, output)

        assert receipt["status"] == "COMPLETE"
        assert receipt["rows"] == {"A": 2, "B": 2, "C": 2, "D": 2}
        raw = json.loads(output.read_text())
        assert raw["input_image_side"] == 112
        for split_index, split in enumerate("ABCD"):
            manifest = read_processed_manifest(output, split)
            assert len(manifest) == 2
            assert manifest.image_indices is not None
            np.testing.assert_array_equal(manifest.image_indices, [0, 1])
            assert all(
                Path(path).name == f"teddy_{split}_images.npy" for path in manifest.image_paths
            )
            np.testing.assert_allclose(manifest.table[1], np.arange(5) / 10 + split_index + 1)
