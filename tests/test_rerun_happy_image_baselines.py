from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from teddy_happy_testcase import TeddyHappyTestCase

SOURCE = Path(__file__).resolve().parents[1] / "python_sh" / "rerun_happy_image_baselines.py"
SPEC = importlib.util.spec_from_file_location("rerun_happy_image_baselines_tested", SOURCE)
assert SPEC is not None and SPEC.loader is not None
rerun = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = rerun
SPEC.loader.exec_module(rerun)


class HappyImageRerunTests(TeddyHappyTestCase):
    def test_catalog_last_row_wins_with_original_data_row_indices(self) -> None:
        path = self.tmp_path / "happy_X"
        path.write_text(
            "# id mag_r u-g g-r r-i i-z z_spec feat1\n"
            "123 1 0 0 0 0 0.100 0\n"
            "456 1 0 0 0 0 0.200 0\n"
            "\n"
            "123 1 0 0 0 0 0.300 0\n",
            encoding="utf-8",
        )

        catalog = rerun.read_catalog(path)

        assert catalog["123"] == rerun.CatalogRow(object_id=123, catalog_row=2, z_spec=0.3)
        assert catalog["456"] == rerun.CatalogRow(object_id=456, catalog_row=1, z_spec=0.2)

    def test_metrics_use_centered_nmad_and_inclusive_outlier_threshold(self) -> None:
        z_spec = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        z_pred = np.array([0.15, 0.5, 1.3], dtype=np.float64)

        result = rerun.compute_metrics(z_spec, z_pred)

        delta = np.array([0.15, 0.0, 0.15], dtype=np.float64)
        assert result["n"] == 3
        self.assertApprox(result["bias"], float(np.median(delta)))
        self.assertApprox(
            result["nmad"], 1.4826 * float(np.median(np.abs(delta - np.median(delta))))
        )
        assert result["outlier_count"] == 2
        self.assertApprox(result["outlier_pct"], 200.0 / 3.0)

    def test_split_frame_preserves_exact_int64_ids_and_catalog_rows(self) -> None:
        exact_id = 2**53 + 11
        path = self.tmp_path / "happy_A"
        path.write_text(
            f"# id mag_r u-g g-r r-i i-z z_spec\n{exact_id} 1 0 0 0 0 0.125\n",
            encoding="utf-8",
        )
        catalog = rerun.read_catalog(path)
        files = [self.tmp_path / f"{exact_id}.npz"]

        frame = rerun.split_frame(files, catalog, "train")

        assert frame.object_id.dtype == np.dtype("int64")
        assert frame.object_id.tolist() == [exact_id]
        assert frame.catalog_row.tolist() == [0]
        assert frame.split.tolist() == ["train"]
        assert frame.z_spec.tolist() == [0.125]

    def test_new_run_directory_refuses_any_existing_path(self) -> None:
        existing = self.tmp_path / "existing"
        existing.mkdir()

        with self.assertRaisesRegex(FileExistsError, expected_regex="refusing to overwrite"):
            rerun.prepare_run_directory(existing)

        fresh = self.tmp_path / "fresh"
        rerun.prepare_run_directory(fresh)
        assert fresh.is_dir()

    def test_normalizer_round_trip_detects_payload_change(self) -> None:
        path = self.tmp_path / "normalizer.json"
        mean = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        std = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32)
        rerun.save_normalizer(path, mean, std, source="synthetic-train-only", train_n=17)
        original_sha = rerun.sha256_file(path)

        loaded = rerun.load_normalizer(path, expected_sha256=original_sha)

        np.testing.assert_array_equal(loaded.mean, mean)
        np.testing.assert_array_equal(loaded.std, std)
        assert loaded.train_n == 17
        assert loaded.source == "synthetic-train-only"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["mean"][0] = 999.0
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, expected_regex="normalizer SHA-256 mismatch"):
            rerun.load_normalizer(path, expected_sha256=original_sha)

    def prediction_frame(
        self, ids: list[int], values: list[float], split: str = "B"
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "object_id": np.asarray(ids, dtype=np.int64),
                "catalog_row": np.arange(len(ids), dtype=np.int64),
                "split": [split] * len(ids),
                "z_spec": np.zeros(len(ids), dtype=np.float64),
                "z_pred": np.asarray(values, dtype=np.float64),
            }
        )

    def test_active_image_models_are_vit_and_capsnet(self) -> None:
        assert rerun.MODEL_NAMES == ("vit_tiny", "capsnet_6ch")

    def test_retired_image_model_configs_are_absent(self) -> None:
        config_dir = Path(__file__).resolve().parents[1] / "configs" / "nn"

        assert not (config_dir / "happy_convnext_rerun.yaml").exists()
        assert not (config_dir / "happy_efficientnet_rerun.yaml").exists()

    def test_common_id_metrics_uses_strict_two_model_intersection(self) -> None:
        predictions = {
            "vit_tiny": self.prediction_frame([1, 2, 5], [0.0, 0.1, 0.4]),
            "capsnet_6ch": self.prediction_frame([1, 2, 6], [0.0, 0.3, 0.4]),
        }

        common, metrics = rerun.common_id_metrics(predictions, "B")

        assert common.object_id.tolist() == [1, 2]
        assert common.catalog_row.tolist() == [0, 1]
        assert len(metrics) == 2
        assert {row.model for row in metrics} == set(predictions)
        assert {row.n for row in metrics} == {2}
        caps = next(row for row in metrics if row.model == "capsnet_6ch")
        assert caps.outlier_count == 1
        self.assertApprox(caps.outlier_pct, 50.0)

    def test_common_id_metrics_rejects_duplicate_prediction_ids(self) -> None:
        duplicate = self.prediction_frame([1, 1], [0.0, 0.1])
        predictions = {name: duplicate for name in rerun.MODEL_NAMES}

        with self.assertRaisesRegex(ValueError, expected_regex="duplicate object_id"):
            rerun.common_id_metrics(predictions, "B")

    def test_generic_fit_and_inference_end_to_end_on_synthetic_npz(self) -> None:
        self.monkeypatch.setenv("OMP_NUM_THREADS", "4")
        self.monkeypatch.setenv("TEDDY_HAPPY_RERUN_WORKERS", "0")
        self.importOrSkip("lightning")
        torch.set_num_threads(1)
        data_root = self.tmp_path / "data"
        ids = np.arange(2**53 + 1, 2**53 + 13, dtype=np.int64)
        rng = np.random.default_rng(7)
        for split in "ABCD":
            images = data_root / f"{split}_imgs"
            images.mkdir(parents=True)
            lines = ["# id mag_r u-g g-r r-i i-z z_spec"]
            for index, object_id in enumerate(ids):
                image = rng.normal(size=(16, 16, 6)).astype(np.float32)
                np.savez(images / f"{object_id}.npz", image=image)
                z_spec = 0.02 + 0.01 * index
                lines.append(f"{object_id} 1 0 0 0 0 {z_spec:.8f}")
            (data_root / f"happy_{split}").write_text("\n".join(lines) + "\n", encoding="utf-8")

        class Tiny(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.head = torch.nn.Sequential(
                    torch.nn.Conv2d(4, 2, kernel_size=1),
                    torch.nn.AdaptiveAvgPool2d(1),
                    torch.nn.Flatten(),
                    torch.nn.Linear(2, 1),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                result: torch.Tensor = self.head(x)
                return result

        from lib.models.registry import NN_FACTORIES

        self.monkeypatch.setitem(NN_FACTORIES, "tiny_test", lambda **kwargs: Tiny())
        config = {
            "model_type": "lightning",
            "estimator": "tiny_test",
            "estimator_params": {},
            "image_catalog": {"id_column": "object_id", "target_column": "z_spec"},
            "data_dir": str(data_root / "A_imgs"),
            "catalog": str(data_root / "happy_A"),
            "crop_size": 112,
            "physics_augment": False,
            "epochs": 1,
            "batch_size": 4,
            "lr": 0.001,
            "weight_decay": 0.01,
            "freeze_epochs": 0,
            "train_ratio": 0.75,
            "seed": 42,
            "num_workers": 0,
            "weighted_sampling": True,
            "target_weight_alpha": 2.0,
            "label_noise": 0.0,
            "head_prefix": "head",
            "rerun": {"expected_cohorts": {split: len(ids) for split in "ABCD"}},
        }
        config_path = self.tmp_path / "happy_tiny_rerun.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        run_dir = self.tmp_path / "run"

        rerun.run_generic(config_path, run_dir, max_samples=None, epochs=None, check_gpu=False)

        assert len((run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 1
        summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
        assert summary["epochs_completed"] == 1
        assert summary["best_epoch"] == 1
        assert summary["train_n"] == 9
        assert summary["val_n"] == 3
        split_ids = pd.read_parquet(run_dir / "split_ids.parquet")
        assert split_ids.object_id.dtype == np.dtype("int64")
        assert set(split_ids.object_id) == set(ids.tolist())
        for split in "BCD":
            predictions = pd.read_parquet(run_dir / "predictions" / f"happy_{split}.parquet")
            assert len(predictions) == len(ids)
            assert predictions.object_id.dtype == np.dtype("int64")
            assert predictions.catalog_row.tolist() == list(range(len(ids)))
            assert np.isfinite(predictions.z_pred).all()
        assert (run_dir / "run_complete.json").is_file()
        assert (run_dir / "artifact_manifest.json").is_file()

    def test_capsnet_loader_adapter_resolves_runtime_dataloader_type(
        self,
    ) -> None:
        import sys
        import types

        module = types.ModuleType("lib.dataloaders.teddy_capsnet")
        expected = (object(), object())
        module.__dict__["get_teddy_capsnet_dataloaders"] = lambda **_kwargs: expected
        self.monkeypatch.setitem(sys.modules, "lib.dataloaders.teddy_capsnet", module)
        raw = {
            "images_dir": "unused_A",
            "catalog_path": "unused_catalog",
            "gz1_parquet": "unused_gz1",
            "num_workers": 4,
        }
        cfg = types.SimpleNamespace(seed=200, crop_size=64, in_channels=6)

        actual = rerun._capsnet_loaders(raw, cfg, 8, labeled_only=True)

        assert actual == expected

    def test_happy_vit_config_accepts_native_64x64_images(self) -> None:
        self.importOrSkip("timm")
        from lib.utils.estimator_loader import load_estimator

        config_path = (
            Path(__file__).resolve().parents[1] / "configs" / "nn" / "happy_vit_rerun.yaml"
        )
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        params = dict(raw["estimator_params"])
        params["pretrained"] = False
        model = load_estimator(raw["estimator"], expected_type=torch.nn.Module, params=params)
        assert isinstance(model, torch.nn.Module)
        model.eval()

        with torch.no_grad():
            output = model(torch.randn(1, 4, 64, 64))

        assert output.shape == (1, 1)

    def test_audit_attempt_override_is_explicit_and_model_scoped(self) -> None:
        overrides = rerun.parse_attempt_overrides(["vit_tiny=vit_tiny_native64"])

        assert overrides == {"vit_tiny": "vit_tiny_native64"}
        for model in ("convnext_tiny", "efficientnet_b0", "unknown"):
            with self.subTest(model=model), self.assertRaisesRegex(
                ValueError, expected_regex="unknown model"
            ):
                rerun.parse_attempt_overrides([f"{model}=attempt"])
        with self.assertRaisesRegex(ValueError, expected_regex="MODEL=PHASE"):
            rerun.parse_attempt_overrides(["vit_tiny"])
