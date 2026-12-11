from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from unittest import TestCase
from unittest.mock import patch

import h5py
import numpy as np
import yaml

from lib.config import load_flow
from photoz.data.euclid_packet import KEYS, holdout_tiles

if TYPE_CHECKING:
    from lib.config.euclid_clip import EuclidClipFlowConfig

ROOT = Path(__file__).resolve().parents[1]
FLOW_YAML = ROOT / "configs/flows/euclid_clip_p_final.yaml"
FINETUNE_YAML = ROOT / "configs/nn/euclid_clip_p_final.yaml"
SEED_PAIRS = [
    (20261025, 20261025),
    (20261026, 20261026),
    (20261025, 20261027),
    (20261026, 20261028),
    (20261025, 20261029),
    (20261026, 20261030),
]


def write_packet(path: Path, extra: bool = False) -> None:
    n = 2 if extra else 8
    ids = np.arange(n, dtype=np.int64) + (100 if extra else 0)
    fields = np.ones(n, dtype=np.uint8) if extra else np.array([1, 1, 0, 1, 1, 1, 2, 2], np.uint8)
    owners = (
        np.array([10, 200], np.int64)
        if extra
        else np.array([100, 200, 300, 10, 11, 12, 20, 200], np.int64)
    )
    with h5py.File(path, "w") as h:
        h["object_id"] = ids
        h["field_code"] = fields
        h["owner_tile"] = owners
        h["role_bitmask"] = (
            np.ones(n, dtype=np.uint8) if extra else np.array([2, 4, 8, 1, 1, 1, 1, 1], np.uint8)
        )
        if not extra:
            h["train_indices"] = np.array([0], np.int64)
            h["valid_indices"] = np.array([1], np.int64)
            h["test_indices"] = np.array([2], np.int64)
            h["ssl_indices"] = np.array([3, 4, 5, 6, 7], np.int64)
            h["train_z"] = np.array([0.1])
            h["valid_z"] = np.array([0.2])
            h["table_descriptor"] = np.zeros((14, 18), np.float32)
        h["image"] = (
            np.arange(n * 12 * 64 * 64, dtype=np.float32).reshape(n, 12, 64, 64) % 101
        ) / 100
        h["image_available"] = np.ones(n, bool)
        if "table_values" not in h:
            h["table_values"] = np.zeros((n, 14, 2), np.float32)
            h["table_mask"] = np.ones((n, 14), bool)
            h["table_available"] = np.ones(n, bool)
        h["spectrum"] = np.zeros((n, 8, 4), np.float32)
        h["spectrum_mask"] = np.ones((n, 8), bool)
        h["spectrum_metadata"] = np.zeros((n, 3), np.float32)
        h["spectrum_available"] = np.ones(n, bool)


def public_config() -> EuclidClipFlowConfig:
    from lib.config.euclid_clip import EuclidClipFlowConfig

    cfg = load_flow(FLOW_YAML, check=True)
    if not isinstance(cfg, EuclidClipFlowConfig):
        raise AssertionError(type(cfg))
    assert cfg.euclid.pretrain is not None
    assert cfg.euclid.classical is not None
    return cfg


class EuclidClipFlowTests(TestCase):
    def test_public_recipe_loads_with_historical_seed_pairs(self) -> None:
        try:
            from lib.config.euclid_clip import EuclidClipFlowConfig
        except ImportError as exc:
            self.fail(str(exc))
        cfg = public_config()
        self.assertIsInstance(cfg, EuclidClipFlowConfig)
        self.assertEqual(cfg.euclid.finetune.seed_pairs, SEED_PAIRS)
        assert cfg.euclid.pretrain is not None
        assert cfg.euclid.classical is not None
        self.assertEqual(cfg.euclid.pretrain.seeds, [20261025, 20261026])
        self.assertEqual(cfg.euclid.classical.learners, ["catboost", "rf", "annz", "llr", "gam"])

    def test_derived_config_preserves_the_historical_recipe(self) -> None:
        try:
            from photoz.euclid_clip_flow import derived_config
        except ImportError as exc:
            self.fail(str(exc))
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "P_final_20261027.yaml"
            derived_config(
                str(FINETUNE_YAML),
                out,
                seed=20261027,
                clip_state="clip_1m_20261025/clip_state.pt",
                out_dir="runs/final",
            )
            raw = yaml.safe_load(out.read_text())
        self.assertEqual(raw["tag"], "P_final")
        self.assertEqual(raw["seed"], 20261027)
        self.assertEqual(raw["clip_state"], "clip_1m_20261025/clip_state.pt")
        self.assertEqual(raw["out_dir"], "runs/final")
        self.assertEqual(raw["epochs"], 40)
        self.assertEqual(raw["z_reweight"], 0.5)
        self.assertEqual(raw["zval_size"], 1500)
        self.assertEqual(raw["zval_seed"], 20261106)
        self.assertEqual(len(raw["table_override"]), 4)
        self.assertEqual(
            [s["name"] for s in raw["eval_sets"]], ["nb", "ho", "d2", "d3", "d4", "d5", "h6"]
        )

    def test_pretrain_skips_existing_checkpoint(self) -> None:
        try:
            from photoz.euclid_clip_flow import run_euclid_pretrain
        except ImportError as exc:
            self.fail(str(exc))
        cfg = public_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.runs_root = root
            existing = root / "clip_1m_20261025/clip_state.pt"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"preserved")
            with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                run_euclid_pretrain(cfg.euclid, root)
            self.assertEqual(existing.read_bytes(), b"preserved")
            fit.assert_called_once()
            self.assertIn("clip_1m_20261026.yaml", fit.call_args.args[0])
            generated = yaml.safe_load((root / "configs/clip_1m_20261026.yaml").read_text())
            self.assertEqual(generated["seed"], 20261026)
            self.assertEqual(generated["epochs"], 12)

    def test_runtime_dispatches_the_prefect_flow(self) -> None:
        from runtime.pipeline import pipeline

        expected = public_config().runs_root / "report"
        with patch("runtime.pipeline.run_euclid_clip_flow", return_value=expected) as flow:
            result = pipeline(str(FLOW_YAML))
        self.assertEqual(result, expected)
        flow.assert_called_once()
        self.assertIsInstance(flow.call_args.args[0], type(public_config()))

    def test_pipeline_calls_every_stage_in_order(self) -> None:
        try:
            from photoz.euclid_clip_flow import run_euclid_clip_pipeline
        except ImportError as exc:
            self.fail(str(exc))
        cfg = public_config()
        with TemporaryDirectory() as tmp:
            cfg.runs_root = Path(tmp)
            names = []
            with (
                patch("photoz.euclid_clip_flow.run_euclid_pretrain") as pre,
                patch("photoz.euclid_clip_flow.run_euclid_finetune") as fine,
                patch("photoz.euclid_clip_flow.run_euclid_inference") as inference,
                patch("photoz.euclid_clip_flow.run_euclid_classical") as classical,
                patch("photoz.euclid_clip_flow.run_euclid_report") as report,
            ):
                for mock, name in (
                    (pre, "pretrain"),
                    (fine, "finetune"),
                    (inference, "inference"),
                    (classical, "classical"),
                    (report, "report"),
                ):
                    mock.side_effect = lambda *args, name=name, **kwargs: names.append(name)
                run_euclid_clip_pipeline(cfg)
            self.assertEqual(names, ["pretrain", "finetune", "inference", "classical", "report"])

    def test_stage_old_exports_the_same_rows_as_the_frozen_exclusions(self) -> None:
        try:
            from tools.euclid_q1.build_pretrain_store import (
                PretrainStoreConfig,
                old_rows,
                stage_old,
            )
        except ImportError as exc:
            self.fail(str(exc))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pilot = root / "dataset.h5"
            extra = root / "extra.h5"
            write_packet(pilot)
            write_packet(extra, extra=True)
            cfg = PretrainStoreConfig(
                keys=root / "keys.txt",
                shards_dir=root / "shards",
                store_dir=root / "store",
                stage_dir=root / "stage",
                pilot_packet=pilot,
                extra_packets=[extra],
                ho_packet=extra,
            )
            from photoz.data.euclid_packet import Packet

            packet = Packet(pilot)
            _, _, held, owner = holdout_tiles(packet)
            fvalid = np.unique(owner[packet.indices["valid"]])
            packet.close()
            sources = old_rows(cfg)
            expected = []
            for path, rows in sources:
                with h5py.File(path, "r") as h:
                    self.assertFalse(
                        np.isin(h["owner_tile"][:][rows], held + fvalid.tolist()).any()
                    )
                    expected.extend(h["object_id"][:][rows].tolist())
            stage_old(cfg)
            with np.load(root / "stage/old_arrays.npz") as arrays:
                self.assertEqual(arrays["object_id"].tolist(), expected)
                self.assertEqual(len(np.unique(arrays["object_id"])), len(expected))
                self.assertEqual(
                    set(KEYS) - {"image"}, set(arrays.files) - {"object_id", "field_code"}
                )
            images = np.load(root / "stage/old_images_f16.npy", mmap_mode="r")
            self.assertEqual(images.shape, (len(expected), 12, 64, 64))
            self.assertEqual(images.dtype, np.float16)
