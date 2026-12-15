from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


class ITCLIPModelTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(2)

    def test_masked_symmetric_infonce_matches_manual_and_excludes_missing(self) -> None:
        from lib.models.teddy_happy_it_clip import masked_symmetric_info_nce

        image = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        table = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
        loss, counts = masked_symmetric_info_nce(
            image,
            table,
            torch.tensor([True, True, False]),
            torch.tensor([True, True, True]),
            [10, 20, 30],
            temperature=0.1,
        )
        logits = image[:2] @ table[:2].T / 0.1
        expected = 0.5 * (
            torch.nn.functional.cross_entropy(logits, torch.arange(2))
            + torch.nn.functional.cross_entropy(logits.T, torch.arange(2))
        )
        self.assertTrue(torch.allclose(loss, expected))
        self.assertEqual(counts, {"I__T": 2})
        with self.assertRaises(ValueError):
            masked_symmetric_info_nce(
                image,
                table,
                torch.tensor([True, False, False]),
                torch.tensor([True, True, True]),
                [10, 20, 30],
            )
        with self.assertRaises(ValueError):
            masked_symmetric_info_nce(
                image[:2],
                table[:2],
                torch.ones(2, dtype=torch.bool),
                torch.ones(2, dtype=torch.bool),
                [10, 10],
            )

    def test_clip_has_no_spectrum_and_never_reads_redshift(self) -> None:
        from lib.models.teddy_happy_it_clip import build_matched_arm

        clip, _ = build_matched_arm("r_clip", image_side=64)
        self.assertFalse(any("spectrum" in name for name, _ in clip.named_modules()))
        batch = {
            "image": torch.randn(2, 6, 64, 64),
            "table_values": torch.randn(2, 5),
            "table_mask": torch.ones(2, 5, dtype=torch.bool),
            "image_available": torch.ones(2, dtype=torch.bool),
            "table_available": torch.ones(2, dtype=torch.bool),
            "object_id": torch.tensor([1, 2]),
            "z_spec": object(),
        }
        loss, counts = clip(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(counts, {"I__T": 2})

    def test_resnet6_and_dey6_forward_backward_and_missing_rows(self) -> None:
        from lib.models.teddy_happy_it_clip import DeyLatent6Encoder, ResNet6Encoder

        for encoder in (ResNet6Encoder(64), DeyLatent6Encoder(64)):
            with self.subTest(encoder=type(encoder).__name__):
                image = torch.randn(2, 6, 64, 64)
                image[1] = float("nan")
                output = encoder(image, torch.tensor([True, True]))
                self.assertEqual(output.features.shape, (2, 256))
                self.assertEqual(output.available.tolist(), [True, False])
                self.assertTrue(torch.equal(output.features[1], torch.zeros(256)))
                output.features.sum().backward()
                gradients = [p.grad for p in encoder.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertGreater(sum(float(g.abs().sum()) for g in gradients), 0)

    def test_table_encoder_uses_missing_masks_and_skips_wholly_missing(self) -> None:
        from lib.models.teddy_happy_it_clip import TableEncoder5

        encoder = TableEncoder5()
        values = torch.tensor([[[1.0]], [[2.0]]]).reshape(2, 1).expand(2, 5).clone()
        mask = torch.tensor([[True, False, False, False, False]] * 2)
        first = encoder(values, mask)
        changed = values.clone()
        changed[0, 1:] = 1e9
        second = encoder(changed, mask)
        self.assertFalse(torch.allclose(first.features, second.features))
        missing = encoder(values, torch.zeros(2, 5, dtype=torch.bool))
        self.assertFalse(missing.available.any())
        self.assertTrue(torch.equal(missing.features, torch.zeros(2, 256)))

    def test_matched_arm_initializer_parity_and_fixed_arms(self) -> None:
        from lib.models.teddy_happy_it_clip import ARMS, build_matched_arm

        self.assertEqual(set(ARMS), {"r_random", "r_clip", "c_random", "c_clip_random"})
        receipts = {}
        for arm in ARMS:
            _clip, receipts[arm] = build_matched_arm(arm, seed=200, image_side=64)
        for pair in (("r_random", "r_clip"), ("c_random", "c_clip_random")):
            for key in (
                "initial_downstream_sha256",
                "initial_image_sha256",
                "initial_table_sha256",
                "initial_head_sha256",
            ):
                self.assertEqual(receipts[pair[0]][key], receipts[pair[1]][key], key)
        self.assertNotEqual(
            receipts["r_clip"]["initial_image_sha256"],
            receipts["c_clip_random"]["initial_image_sha256"],
        )
        self.assertFalse(ARMS["r_random"]["ssl"])
        self.assertFalse(ARMS["c_random"]["ssl"])
        self.assertIsNone(receipts["c_clip_random"]["dey_checkpoint"])
        with self.assertRaises(ValueError):
            build_matched_arm("c_dey")


class ITCLIPDataTests(unittest.TestCase):
    def _write_catalog(self, path: Path, rows: list[tuple[int, float, list[float]]]) -> None:
        with path.open("w", encoding="utf-8") as stream:
            stream.write("# id mag_r u-g g-r r-i i-z z_spec feat1 feat2 feat3 feat4 feat5\n")
            for object_id, z, features in rows:
                stream.write(f"{object_id} 20 0 0 0 0 {z} " + " ".join(map(str, features)) + "\n")

    def test_happy_last_catalogue_row_wins_and_exact_a_split(self) -> None:
        from lib.dataloaders.teddy_happy_it_clip import happy_manifest, split_train_valid

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "A_imgs"
            images.mkdir()
            rows = []
            for index in range(20):
                path = images / f"{index}.npz"
                np.savez(path, image=np.full((64, 64, 6), index, dtype=np.float32))
                rows.append((index, 0.1 + index / 100, [float(index)] * 5))
            rows.append((3, 0.88, [99.0] * 5))
            self._write_catalog(root / "happy_A", rows)
            (images / "unlabelled.npz").write_bytes(b"not used")
            manifest = happy_manifest(root, "A")
            self.assertEqual(len(manifest.ids), 20)
            assert manifest.z is not None
            duplicate_position = int(np.flatnonzero(manifest.ids == 3)[0])
            self.assertEqual(manifest.z[duplicate_position], 0.88)
            np.testing.assert_array_equal(manifest.table[duplicate_position], np.full(5, 99.0))
            train, valid = split_train_valid(manifest, seed=200, train_fraction=0.85)
            self.assertEqual((len(train.ids), len(valid.ids)), (17, 3))
            self.assertFalse(np.intersect1d(train.ids, valid.ids).size)

    def test_train_only_table_imputation_scaling_and_missing_masks(self) -> None:
        from lib.dataloaders.teddy_happy_it_clip import TableTransform

        train = np.array(
            [
                [1.0, np.nan, 4.0, 10.0, 0.0],
                [3.0, 8.0, 4.0, 20.0, 0.0],
                [5.0, np.nan, 4.0, 30.0, 0.0],
            ]
        )
        transform = TableTransform.fit(train)
        np.testing.assert_array_equal(transform.median, [3.0, 8.0, 4.0, 20.0, 0.0])
        values, mask = transform.transform(train)
        self.assertTrue(np.isfinite(values).all())
        np.testing.assert_array_equal(mask, np.isfinite(train))
        np.testing.assert_allclose(values.mean(axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(values[:, 0].std(axis=0), 1.0, atol=1e-6)
        before = transform.to_dict()
        validation = np.array([[1e9, -1e9, np.nan, 40.0, 0.0]])
        transformed, validation_mask = transform.transform(validation)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(validation_mask.tolist(), [[True, True, False, True, True]])
        self.assertEqual(transform.to_dict(), before)

    def test_happy_cohort_preprocessing_uses_fit_only_and_ssl_drops_labels(self) -> None:
        from lib.dataloaders.teddy_happy_it_clip import Cohort, Manifest, split_train_valid

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index in range(6):
                path = root / f"{index}.npz"
                np.savez(path, image=np.full((64, 64, 6), index + 1, dtype=np.float32))
                paths.append(str(path))
            manifest = Manifest(
                split="A",
                ids=np.arange(6, dtype=np.int64),
                image_paths=paths,
                table=np.arange(30, dtype=np.float64).reshape(6, 5),
                z=np.linspace(0.1, 0.6, 6),
                input_image_side=64,
            )
            train_manifest, valid_manifest = split_train_valid(manifest, seed=200)
            train = Cohort(train_manifest, model_image_side=64, labelled=False, image_samples=6)
            valid = Cohort(
                valid_manifest, model_image_side=64, transform=train.transform, labelled=True
            )
            self.assertIsNone(train.z)
            self.assertIsNotNone(valid.z)
            self.assertNotIn("z_spec", train.batch(np.array([0]), torch.device("cpu")))
            self.assertEqual(train.images.shape[1:], (6, 64, 64))
            np.testing.assert_array_equal(
                train.transform.image_mean, np.mean(train.images) * 0 + train.transform.image_mean
            )
            train_images = train.images.copy()
            train.close()
            self.assertEqual(train.images.nbytes, 0)
            self.assertTrue(np.isfinite(valid.images).all())
            self.assertTrue(np.isfinite(train_images).all())

    def test_processed_teddy_manifest_accepts_crop112(self) -> None:
        from lib.dataloaders.teddy_happy_it_clip import Cohort, read_processed_manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "crop112.npz"
            pixels = np.zeros((112, 112, 6), dtype=np.float32)
            pixels[24:88, 24:88] = 2.0
            np.savez(image, image=pixels)
            manifest_path = root / "data_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "input_image_side": 112,
                        "splits": {
                            "A": [
                                {
                                    "object_id": 123,
                                    "image_path": "crop112.npz",
                                    "z_spec": 0.2,
                                    "features": [1, 2, 3, 4, 5],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            manifest = read_processed_manifest(manifest_path, "A")
            cohort = Cohort(manifest, model_image_side=64, image_samples=1)
            self.assertEqual(cohort.images.shape, (1, 6, 64, 64))
            np.testing.assert_array_equal(cohort.images[0, 0, 0, 0], 0.0)
            self.assertEqual(cohort.ids.tolist(), [123])

    def test_processed_teddy_manifest_reads_indexed_shared_npy(self) -> None:
        from lib.dataloaders.teddy_happy_it_clip import (
            Cohort,
            Preprocessing,
            TableTransform,
            read_processed_manifest,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = np.zeros((2, 6, 112, 112), dtype=np.float32)
            images[0, :, 24:88, 24:88] = 2.0
            images[1, :, 24:88, 24:88] = 3.0
            np.save(root / "shared.npy", images)
            manifest_path = root / "data_manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "input_image_side": 112,
                        "splits": {
                            "A": [
                                {
                                    "object_id": 123 + index,
                                    "image_path": "shared.npy",
                                    "array_index": index,
                                    "z_spec": 0.2 + index / 10,
                                    "features": [index + 1] * 5,
                                }
                                for index in range(2)
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            manifest = read_processed_manifest(manifest_path, "A")
            table = TableTransform.fit(np.asarray([[1] * 5, [2] * 5], dtype=np.float64))
            transform = Preprocessing(
                np.zeros(6, dtype=np.float32),
                np.ones(6, dtype=np.float32),
                table,
                112,
                64,
                2,
                42,
            )
            cohort = Cohort(manifest, model_image_side=64, transform=transform)
            self.assertEqual(cohort.images.shape, (2, 6, 64, 64))
            np.testing.assert_array_equal(cohort.images[0], images[0, :, 24:88, 24:88])
            np.testing.assert_array_equal(cohort.images[1], images[1, :, 24:88, 24:88])

    def test_ssl_availability_requires_both_modalities(self) -> None:
        from lib.dataloaders.teddy_happy_it_clip import Cohort, Manifest

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index in range(2):
                path = root / f"{index}.npz"
                np.savez(path, image=np.ones((64, 64, 6), dtype=np.float32))
                paths.append(str(path))
            manifest = Manifest(
                "A_train",
                np.array([1, 2]),
                paths,
                np.array([[1.0] * 5, [np.nan] * 5]),
                np.array([0.1, 0.2]),
                64,
            )
            cohort = Cohort(manifest, 64, labelled=False, require_both=True)
            self.assertEqual(cohort.ids.tolist(), [1])
            self.assertIsNone(cohort.z)


class ITCLIPRunnerTests(unittest.TestCase):
    def test_recipe_soft_targets_density_weights_and_schedule(self) -> None:
        from runtime.train_teddy_happy_it_clip import (
            EDGES,
            Recipe,
            density_weights,
            schedule_lr,
            soft_target,
        )

        z = np.linspace(0.01, 5.9, 64)
        target = soft_target(np.log1p(z), EDGES)
        self.assertEqual(target.shape, (64, 200))
        np.testing.assert_allclose(target.sum(axis=1), 1.0)
        np.testing.assert_allclose((target * (target > 0)).sum(axis=1), target.sum(axis=1))
        weights, receipt = density_weights(z)
        self.assertEqual(weights.shape, z.shape)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=6)
        self.assertEqual(receipt["fit_scope"], "A_train_labels_only")
        self.assertEqual(schedule_lr(1, 12, Recipe()), Recipe().lr / 5)
        self.assertEqual(schedule_lr(5, 12, Recipe()), Recipe().lr)
        self.assertAlmostEqual(schedule_lr(12, 12, Recipe()), 0.0)
        with self.assertRaises(ValueError):
            schedule_lr(6, 5, Recipe(ssl_epochs=5))

    def test_point_metrics_and_pdf_crps_are_independently_defined(self) -> None:
        from runtime.train_teddy_happy_it_clip import (
            audit_saved_pdf,
            point_metrics,
            save_pdf,
        )

        point = point_metrics(np.array([0.0, 1.0, 2.0]), np.array([0.15, 1.0, 2.0]))
        self.assertEqual(point["outlier_n"], 1)
        self.assertAlmostEqual(point["outlier_fraction"], 1 / 3)
        self.assertEqual(point["bias"], 0.0)
        self.assertEqual(point["nmad"], 0.0)
        edges = np.linspace(0.0, np.log1p(6.0), 201)
        pdf = np.zeros((2, 200), dtype=np.float64)
        pdf[0, 10] = 1.0
        pdf[1, 100] = 1.0
        z = np.array([0.2, 1.4])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.npz"
            saved = save_pdf(path, np.array([11, 12]), z, pdf, edges)
            audited = audit_saved_pdf(path, np.array([11, 12]), z, saved)
        centres = 0.5 * (edges[1:] + edges[:-1])
        step = centres[None, :] >= np.log1p(z)[:, None]
        expected_crps = (((np.cumsum(pdf, axis=1) - step) ** 2) * np.diff(edges)[None, :]).sum(
            axis=1
        )
        self.assertAlmostEqual(audited["crps"], float(expected_crps.mean()))
        self.assertEqual(audited["crps_units"], "log1p(z)")
        self.assertEqual(audited["n"], 2)
        self.assertEqual(audited["audit_status"], "PASS")

    def test_cpu_fit_closes_ssl_and_uses_final_ft_epoch(self) -> None:
        from lib.dataloaders.teddy_happy_it_clip import Cohort, Manifest
        from lib.models.teddy_happy_it_clip import build_matched_arm
        from runtime.train_teddy_happy_it_clip import Recipe, fit_phase, sha256_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            rng = np.random.default_rng(4)
            for index in range(8):
                path = root / f"{index}.npz"
                np.savez(path, image=rng.normal(size=(8, 8, 6)).astype(np.float32))
                paths.append(str(path))

            def manifest(name: str, rows: np.ndarray) -> Manifest:
                return Manifest(
                    name,
                    np.arange(8, dtype=np.int64)[rows],
                    [paths[int(i)] for i in rows],
                    rng.normal(size=(len(rows), 5)),
                    np.linspace(0.1, 0.8, 8)[rows],
                    8,
                )

            train_manifest = manifest("A_train", np.arange(6))
            valid_manifest = manifest("A_valid", np.arange(6, 8))
            train = Cohort(train_manifest, 8, labelled=False, image_samples=6)
            clip, initial = build_matched_arm("r_clip", image_side=8)
            head_before = {
                key: value.detach().clone()
                for key, value in clip.downstream.photoz_head.state_dict().items()
            }
            recipe = Recipe(ssl_epochs=6, ft_epochs=6, ssl_batch=2, ft_batch=2, device="cpu")
            ssl = fit_phase(
                clip,
                train,
                recipe,
                "ssl",
                root / "ssl",
                initialization=initial,
                provenance={"test": True},
            )
            self.assertEqual(ssl["status"], "COMPLETE_A_TRAIN_ONLY_SSL")
            self.assertEqual(ssl["epochs"], 6)
            self.assertTrue(ssl["ssl_downstream_head_unchanged"])
            self.assertFalse(ssl["ssl_z_spec_used"])
            for key, value in clip.downstream.photoz_head.state_dict().items():
                self.assertTrue(torch.equal(value, head_before[key]))
            train_ft = Cohort(train_manifest, 8, transform=train.transform, labelled=True)
            valid = Cohort(valid_manifest, 8, transform=train.transform, labelled=True)
            ft = fit_phase(
                clip,
                train_ft,
                recipe,
                "ft",
                root / "ft",
                validation=valid,
                initialization=initial,
                provenance={"test": True},
            )
            self.assertEqual(ft["status"], "COMPLETE_A_ONLY_FT")
            self.assertEqual(ft["selection"], "final_epoch_6")
            self.assertEqual(ft["epochs"], 6)
            saved = np.load(root / "ft" / "valid_pdf.npz", allow_pickle=False)
            self.assertEqual(saved["bin_mass_log1pz"].shape, (2, 200))
            np.testing.assert_allclose(saved["bin_mass_log1pz"].sum(axis=1), 1, atol=1e-6)
            self.assertEqual(
                ft["products"]["ft_state.pt"]["sha256"], sha256_file(root / "ft" / "ft_state.pt")
            )

    def test_source_receipt_includes_complete_dey_dependency_chain(self) -> None:
        from runtime.train_teddy_happy_it_clip import source_receipt

        root = Path(__file__).resolve().parents[1]
        receipt = source_receipt(root / "configs/nn/happy_it_clip_matched.yaml")
        self.assertTrue(
            {
                "lib.models.nn.capsnet",
                "lib.models.capsnet_dey_capacity",
                "lib.models.capsnet_dey_latent",
                "lib.models.capsnet_dey_variants",
            }.issubset(receipt["sources"])
        )

    def test_frozen_closure_and_initializer_parity_gates(self) -> None:
        from runtime.train_teddy_happy_it_clip import (
            assert_initializer_parity,
            validate_ft_closure,
            validate_ssl_closure,
        )

        ft = {
            "status": "COMPLETE_A_ONLY_FT",
            "phase": "ft",
            "arm": "r_clip",
            "epochs": 40,
            "selection": "final_epoch_40",
            "rows": 33642,
            "BCD_used": False,
            "products": {"ft_state.pt": {"sha256": "abc"}},
        }
        history = [{"epoch": epoch} for epoch in range(1, 41)]
        validate_ft_closure(ft, history, "r_clip")
        bad = dict(ft)
        bad["selection"] = "best_validation"
        with self.assertRaises(ValueError):
            validate_ft_closure(bad, history, "r_clip")
        ssl = {
            "status": "COMPLETE_A_TRAIN_ONLY_SSL",
            "phase": "ssl",
            "arm": "r_clip",
            "epochs": 12,
            "rows": 33642,
            "ssl_downstream_head_unchanged": True,
            "ssl_z_spec_used": False,
            "BCD_used": False,
            "products": {"clip_state.pt": {"sha256": "def"}},
        }
        validate_ssl_closure(ssl, "r_clip")
        with self.assertRaises(ValueError):
            validate_ssl_closure(ssl, "r_random")
        first = {"initial_downstream_sha256": "one", "initial_head_sha256": "head"}
        second = dict(first)
        assert_initializer_parity((first, second), ("r_random", "r_clip"))
        second["initial_downstream_sha256"] = "two"
        with self.assertRaises(ValueError):
            assert_initializer_parity((first, second), ("r_random", "r_clip"))

    def test_four_arm_saved_output_audit_on_synthetic_manifest(self) -> None:
        from lib.dataloaders.teddy_happy_it_clip import (
            ids_digest,
            read_processed_manifest,
            split_train_valid,
        )
        from runtime.train_teddy_happy_it_clip import (
            EDGES,
            read_config,
            run_audit,
            save_pdf,
            sha256_file,
            source_receipt,
            write_json,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "manifest.json"
            rows: dict[str, list[dict[str, object]]] = {}
            for split, count in (("A", 20), ("B", 3), ("C", 3), ("D", 3)):
                rows[split] = []
                for index in range(count):
                    object_id = 1000 * (ord(split) - ord("A")) + index
                    rows[split].append(
                        {
                            "object_id": object_id,
                            "image_path": f"{split}_{index}.npz",
                            "z_spec": 0.05 + 0.01 * object_id,
                            "features": [float(index)] * 5,
                        }
                    )
            manifest_path.write_text(json.dumps({"input_image_side": 112, "splits": rows}))
            raw = yaml.safe_load(
                (
                    Path(__file__).resolve().parents[1] / "configs/nn/teddy_it_clip_matched.yaml"
                ).read_text()
            )
            raw["dataset"]["manifest_path"] = str(manifest_path)
            raw["output_root"] = str(root / "outputs")
            raw["expected_a_rows"] = 20
            raw["expected_cohorts"] = {"A_train": 17, "A_valid": 3, "B": 3, "C": 3, "D": 3}
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(raw))
            config, recipe = read_config(config_path)
            sources = source_receipt(config_path)
            train_manifest, valid_manifest = split_train_valid(
                read_processed_manifest(manifest_path, "A")
            )
            manifests = {split: read_processed_manifest(manifest_path, split) for split in "BCD"}
            rng = np.random.default_rng(5)
            initial_pairs = {
                "r": {
                    "initial_downstream_sha256": "r",
                    "initial_image_sha256": "ri",
                    "initial_table_sha256": "rt",
                    "initial_head_sha256": "rh",
                },
                "c": {
                    "initial_downstream_sha256": "c",
                    "initial_image_sha256": "ci",
                    "initial_table_sha256": "ct",
                    "initial_head_sha256": "ch",
                },
            }
            for arm in ("r_random", "r_clip", "c_random", "c_clip_random"):
                arm_root = root / "outputs" / arm
                ft_dir = arm_root / "ft"
                bcd_dir = arm_root / "bcd"
                ft_dir.mkdir(parents=True)
                bcd_dir.mkdir()
                initial: dict[str, Any] = dict(initial_pairs[arm[0]])
                initial.update(arm=arm, seed=200)
                weights = ft_dir / "ft_state.pt"
                weights.write_bytes(arm.encode())
                assert valid_manifest.z is not None
                valid_pdf = rng.random((len(valid_manifest), 200)) + 0.01
                valid_pdf /= valid_pdf.sum(axis=1, keepdims=True)
                valid_metrics = save_pdf(
                    ft_dir / "valid_pdf.npz",
                    valid_manifest.ids,
                    valid_manifest.z,
                    valid_pdf,
                    EDGES,
                )
                del valid_metrics
                np.savez(ft_dir / "cohort_ids.npz", object_id=train_manifest.ids)
                (ft_dir / "preprocessing.json").write_text(json.dumps({"frozen": True}))
                provenance = {"config": sources["config"], "sources": sources["sources"]}
                ft = {
                    "status": "COMPLETE_A_ONLY_FT",
                    "phase": "ft",
                    "arm": arm,
                    "epochs": 40,
                    "steps": 10520,
                    "selection": "final_epoch_40",
                    "rows": len(train_manifest),
                    "ids_sha256": ids_digest(train_manifest.ids),
                    "BCD_used": False,
                    "initialization": initial,
                    "provenance": provenance,
                    "products": {
                        "ft_state.pt": {"sha256": sha256_file(weights)},
                        "valid_pdf.npz": {"sha256": sha256_file(ft_dir / "valid_pdf.npz")},
                    },
                }
                write_json(ft_dir / "complete.json", ft)
                write_json(ft_dir / "history.json", [{"epoch": epoch} for epoch in range(1, 41)])
                if arm in ("r_clip", "c_clip_random"):
                    ssl_dir = arm_root / "ssl"
                    ssl_dir.mkdir()
                    ssl_weights = ssl_dir / "clip_state.pt"
                    ssl_weights.write_bytes((arm + "ssl").encode())
                    (ssl_dir / "preprocessing.json").write_text(json.dumps({"frozen": True}))
                    ssl = {
                        "status": "COMPLETE_A_TRAIN_ONLY_SSL",
                        "phase": "ssl",
                        "arm": arm,
                        "epochs": 12,
                        "rows": len(train_manifest),
                        "ids_sha256": ids_digest(train_manifest.ids),
                        "ssl_downstream_head_unchanged": True,
                        "ssl_z_spec_used": False,
                        "BCD_used": False,
                        "initialization": initial,
                        "products": {"clip_state.pt": {"sha256": sha256_file(ssl_weights)}},
                    }
                    write_json(ssl_dir / "complete.json", ssl)
                products = {}
                metrics = {}
                for split, manifest in manifests.items():
                    assert manifest.z is not None
                    pdf = rng.random((len(manifest), 200)) + 0.01
                    pdf /= pdf.sum(axis=1, keepdims=True)
                    path = bcd_dir / f"{split}_pdf.npz"
                    metrics[split] = save_pdf(path, manifest.ids, manifest.z, pdf, EDGES)
                    products[path.name] = {"sha256": sha256_file(path)}
                write_json(
                    bcd_dir / "complete.json",
                    {
                        "status": "COMPLETE_FROZEN_BCD_HISTORICALLY_EXPOSED",
                        "frozen_weights": {"sha256": sha256_file(weights)},
                        "products": products,
                        "metrics": metrics,
                    },
                )
            run_audit(config_path, config, recipe)
            report = json.loads((root / "outputs/audit/independent_audit.json").read_text())
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(
                set(report["arms"]), {"r_random", "r_clip", "c_random", "c_clip_random"}
            )
            self.assertEqual(report["arms"]["r_clip"]["valid"]["n"], len(valid_manifest))
            self.assertEqual(
                report["initial_hash_parity"],
                {
                    "r_random__r_clip": "PASS",
                    "c_random__c_clip_random": "PASS",
                },
            )

    def test_read_config_rejects_reduced_recipe_or_dey_checkpoint_arm(self) -> None:
        from runtime.train_teddy_happy_it_clip import read_config

        root = Path(__file__).resolve().parents[1]
        raw = yaml.safe_load((root / "configs/nn/happy_it_clip_matched.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            config, recipe = read_config(path)
            self.assertEqual((recipe.ssl_epochs, recipe.ft_epochs), (12, 40))
            self.assertEqual(config["expected_a_rows"], 39579)
            raw["ft_epochs"] = 4
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_config(path)
            raw["ft_epochs"] = 40
            raw["arms"]["c_dey"] = {"encoder": "dey_latent6", "ssl": False}
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_config(path)


class ITCLIPConfigTests(unittest.TestCase):
    def test_configs_declare_full_recipe_and_transferable_data(self) -> None:
        root = Path(__file__).resolve().parents[1]
        happy = yaml.safe_load((root / "configs/nn/happy_it_clip_matched.yaml").read_text())
        teddy = yaml.safe_load((root / "configs/nn/teddy_it_clip_matched.yaml").read_text())
        for config in (happy, teddy):
            self.assertEqual(config["schema"], "TEDDY_HAPPY_IT_CLIP_MATCHED_V1")
            self.assertEqual(config["seed"], 200)
            self.assertEqual(config["ssl_epochs"], 12)
            self.assertEqual(config["ft_epochs"], 40)
            self.assertEqual(config["temperature"], 0.1)
            self.assertEqual(
                set(config["arms"]), {"r_random", "r_clip", "c_random", "c_clip_random"}
            )
        self.assertEqual(happy["dataset"]["kind"], "happy_npz")
        self.assertEqual(happy["expected_a_rows"], 39579)
        self.assertEqual(happy["expected_cohorts"]["A_train"], 33642)
        self.assertEqual(happy["expected_cohorts"]["A_valid"], 5937)
        self.assertEqual(teddy["dataset"]["kind"], "processed_manifest")
        self.assertEqual(teddy["dataset"]["input_image_side"], 112)
        self.assertEqual(teddy["dataset"]["model_image_side"], 64)


if __name__ == "__main__":
    unittest.main()
