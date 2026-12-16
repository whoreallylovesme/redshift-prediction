from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from teddy_happy_testcase import TeddyHappyTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python_sh.rerun_teddy_image_baselines import (
    MODEL_NAMES,
    build_model,
    compute_normalizer,
    make_split_indices,
    photoz_metrics,
)
from python_sh.stage_teddy_hf import (
    central_crop_chw,
    extract_shard,
    load_ledger_shards,
    read_catalog,
    receipt_matches,
    validate_resume_state,
    verify_shard,
)


class TeddyImageRerunTests(TeddyHappyTestCase):
    def test_central_crop_chw_uses_center_and_channel_first(self) -> None:
        image = np.arange(4 * 4 * 2, dtype="<f4").reshape(4, 4, 2)

        cropped = central_crop_chw(image.tobytes(), 4, 4, 2, 2)

        np.testing.assert_array_equal(cropped, image[1:3, 1:3].transpose(2, 0, 1))
        assert cropped.dtype == np.dtype("<f4")

    def test_central_crop_chw_rejects_invalid_buffer(self) -> None:
        with self.assertRaisesRegex(ValueError, expected_regex="Image byte size"):
            central_crop_chw(b"bad", 4, 4, 2, 2)

    def test_catalog_last_row_wins_with_original_row_number(self) -> None:
        catalog = self.tmp_path / "teddy_B"
        catalog.write_text(
            "# object_id catalogue\n"
            "101 0 0 0 0 0 0.10 0 0 0 0 0\n"
            "101 0 0 0 0 0 0.90 0 0 0 0 0\n"
            "202 0 0 0 0 0 0.20 0 0 0 0 0\n"
        )

        rows = read_catalog(catalog)

        self.assertApprox(rows[101].z_spec, 0.90)
        assert rows[101].catalog_row == 1
        assert rows[202].catalog_row == 2

    def test_ledger_uses_latest_record_and_preserves_shard_order(self) -> None:
        ledger = self.tmp_path / "upload_ledger.jsonl"
        records = [
            {
                "path": "data/teddy/A-00001-of-00002.parquet",
                "rows": 1,
                "bytes": 2,
                "sha256": "b" * 64,
            },
            {"path": "data/happy/A-00000-of-00001.parquet", "rows": 9, "bytes": 9, "sha256": "x"},
            {
                "path": "data/teddy/A-00000-of-00002.parquet",
                "rows": 1,
                "bytes": 1,
                "sha256": "a" * 64,
            },
            {
                "path": "data/teddy/A-00000-of-00002.parquet",
                "rows": 1,
                "bytes": 3,
                "sha256": "c" * 64,
            },
        ]
        ledger.write_text("".join(json.dumps(record) + "\n" for record in records))

        shards = load_ledger_shards(ledger, "A")

        assert [record["sha256"] for record in shards] == ["c" * 64, "b" * 64]

    def test_verify_shard_checks_size_and_sha256(self) -> None:
        shard = self.tmp_path / "shard.parquet"
        payload = b"verified payload"
        shard.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()

        verify_shard(shard, len(payload), digest)
        with self.assertRaisesRegex(ValueError, expected_regex="size mismatch"):
            verify_shard(shard, len(payload) + 1, digest)
        with self.assertRaisesRegex(ValueError, expected_regex="SHA-256 mismatch"):
            verify_shard(shard, len(payload), "0" * 64)

    def test_extract_shard_returns_images_and_catalog_lineage(self) -> None:
        image = np.arange(224 * 224 * 6, dtype="<f4").reshape(224, 224, 6)
        table = pa.Table.from_pydict(
            {
                "object_id": [101, 202],
                "split": ["A", "A"],
                "z_spec": [0.1, 0.2],
                "image": [image.tobytes(), (image + 1).tobytes()],
                "height": [224, 224],
                "width": [224, 224],
                "channels": [6, 6],
            }
        )
        shard = self.tmp_path / "shard.parquet"
        pq.write_table(table, shard)
        catalog = self.tmp_path / "teddy_A"
        catalog.write_text("101 0 0 0 0 0 0.1 0 0 0 0 0\n202 0 0 0 0 0 0.2 0 0 0 0 0\n")

        images, metadata = extract_shard(shard, read_catalog(catalog), crop_size=112)

        assert images.shape == (2, 6, 112, 112)
        np.testing.assert_array_equal(images[1], (image + 1)[56:168, 56:168].transpose(2, 0, 1))
        assert [row["object_id"] for row in metadata] == [101, 202]
        assert [row["catalog_row"] for row in metadata] == [0, 1]
        assert [row["source_row"] for row in metadata] == [0, 1]

    def test_photoz_metrics_uses_shared_delta_and_inclusive_outlier(self) -> None:
        z_spec = np.array([0.0, 1.0, 0.5])
        z_pred = np.array([0.0, 1.3, 0.5])

        metrics = photoz_metrics(z_spec, z_pred)

        assert metrics["n"] == 3
        self.assertApprox(metrics["bias"], 0.0)
        self.assertApprox(metrics["nmad_1_4826"], 0.0)
        self.assertApprox(metrics["outlier_fraction"], 1 / 3)
        assert metrics["outlier_count"] == 1

    def test_make_split_indices_is_reproducible_and_disjoint(self) -> None:
        train, val = make_split_indices(20, train_ratio=0.8, seed=42)
        train_again, val_again = make_split_indices(20, train_ratio=0.8, seed=42)

        assert len(train) == 16
        assert len(val) == 4
        assert not set(train) & set(val)
        np.testing.assert_array_equal(train, train_again)
        np.testing.assert_array_equal(val, val_again)

    def test_normalizer_depends_only_on_train_indices(self) -> None:
        train_images = np.ones((4, 6, 2, 2), dtype=np.float32)
        unused_images = np.full((2, 6, 2, 2), 1_000_000, dtype=np.float32)
        images = np.concatenate([train_images, unused_images])
        train = np.arange(4)

        standard = compute_normalizer(images, train, mode="standard", sample_size=4)
        quantile = compute_normalizer(images, train, mode="quantile", sample_size=4)

        np.testing.assert_array_equal(standard["mean"], np.ones(6))
        np.testing.assert_array_equal(standard["std"], np.ones(6))
        np.testing.assert_array_equal(quantile["median"], np.ones(6))
        np.testing.assert_array_equal(quantile["q99"], np.ones(6))
        self.assertApprox(quantile["target_scale"], 0.05)

    def test_active_models_are_vit_and_capsnet(self) -> None:
        self.assertEqual(MODEL_NAMES, ("vit_tiny", "capsnet6ch"))

    def test_vit_builds_fresh_four_channel_regressor(self) -> None:
        model = build_model("vit_tiny", in_channels=4, pretrained=False)

        assert any(name.startswith("head") for name, _ in model.named_parameters())
        assert sum(parameter.numel() for parameter in model.parameters()) > 1_000_000

    def test_removed_generic_architectures_are_rejected(self) -> None:
        for architecture in ("convnext_tiny", "efficientnet_b0"):
            with self.subTest(architecture=architecture):
                with self.assertRaisesRegex(
                    ValueError, expected_regex="Unknown generic architecture"
                ):
                    build_model(architecture, in_channels=4, pretrained=False)

    def test_legacy_shard_receipt_is_accepted_for_verified_resume(self) -> None:
        metadata = self.tmp_path / "metadata.parquet"
        metadata.write_bytes(b"metadata")
        receipt = self.tmp_path / "receipt.json"
        record = {
            "path": "data/teddy/B-00000-of-00001.parquet",
            "rows": 10,
            "bytes": 20,
            "sha256": "a" * 64,
        }
        receipt.write_text(
            json.dumps(
                {
                    "source_sha256": "old-source",
                    "sha256": "a" * 64,
                    "bytes": 20,
                    "array_start": 0,
                    "rows": 10,
                }
            )
        )

        assert receipt_matches(receipt, record, 0, {"old-source", "new-source"}, metadata)

    def test_resume_source_change_requires_explicit_matching_override(self) -> None:
        previous = {"source_sha256": "old", "rows": 10, "selected_shards": ["shard"]}
        current = {"source_sha256": "new", "rows": 10, "selected_shards": ["shard"]}

        assert validate_resume_state(previous, current, "old") == {"old", "new"}
        with self.assertRaisesRegex(ValueError, expected_regex="resume state differs"):
            validate_resume_state(previous, current, None)
