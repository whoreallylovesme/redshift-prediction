from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import TYPE_CHECKING
from unittest import TestCase
from unittest.mock import Mock, patch

import yaml
from click.testing import CliRunner

from lib.config import load_flow

if TYPE_CHECKING:
    from lib.config.euclid_clip import EuclidClipFlowConfig

ROOT = Path(__file__).resolve().parents[1]
FLOW_YAML = ROOT / "examples/configs/euclid_clip_p_final_no_stars_z15.yaml"
SELECTION_YAML = ROOT / "configs/nn/euclid_zmax_selection.yaml"
FINETUNE_YAML = ROOT / "configs/nn/euclid_clip_p_final_no_stars_z15.yaml"
CLASSICAL_YAML = ROOT / "configs/nn/euclid_classical_no_stars_z15.yaml"
NO_STARS_FINETUNE_YAML = ROOT / "configs/nn/euclid_clip_p_final_no_stars.yaml"
NO_STARS_CLASSICAL_YAML = ROOT / "configs/nn/euclid_classical_no_stars.yaml"
RUNS_ROOT = Path("runs/euclid_clip_p_final_no_stars_z15")
TAG = "P_final_no_stars_z15"
BASE_SELECTION = "runs/euclid_clip_p_final_no_stars/selection/selection.npz"
BASE_SELECTION_SHA256 = "75b74056faf0eb8feb48e23b1a4de555b6f576530e79ebd81dcc630eba27d132"
SEED_PAIRS = [
    (20261025, 20261025),
    (20261026, 20261026),
    (20261025, 20261027),
    (20261026, 20261028),
    (20261025, 20261029),
    (20261026, 20261030),
]
LEARNERS = ["catboost", "rf", "annz", "llr", "gam"]


def read_yaml(path: Path) -> dict:
    if not path.exists():
        raise AssertionError(f"missing recipe file: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AssertionError(type(raw))
    return raw


def flow_config() -> EuclidClipFlowConfig:
    from lib.config.euclid_clip import EuclidClipFlowConfig

    if not FLOW_YAML.exists():
        raise AssertionError(f"missing recipe file: {FLOW_YAML}")
    cfg = load_flow(FLOW_YAML, check=True)
    if not isinstance(cfg, EuclidClipFlowConfig):
        raise AssertionError(type(cfg))
    return cfg


def generated_yaml(root: Path, name: str) -> dict:
    return read_yaml(root / "configs" / name)


class EuclidClipZ15FlowTests(TestCase):
    def test_active_recipe_loads_without_report(self) -> None:
        from runtime.pipeline import main

        result = CliRunner().invoke(main, ["--config", str(FLOW_YAML), "--check"])
        self.assertEqual(result.exit_code, 0, result.output)
        raw = read_yaml(FLOW_YAML)
        self.assertNotIn("report", raw["euclid"])
        cfg = flow_config()
        self.assertEqual(cfg.runs_root, RUNS_ROOT)
        self.assertIsNone(cfg.euclid.report)
        assert cfg.euclid.selection is not None
        self.assertTrue(cfg.euclid.selection.enabled)
        self.assertEqual(cfg.euclid.selection.config, "configs/nn/euclid_zmax_selection.yaml")
        assert cfg.euclid.pretrain is not None
        self.assertTrue(cfg.euclid.pretrain.enabled)
        self.assertEqual(cfg.euclid.pretrain.config, "configs/nn/euclid_clip_pretrain.yaml")
        self.assertEqual(cfg.euclid.pretrain.seeds, [20261025, 20261026])
        self.assertTrue(cfg.euclid.finetune.enabled)
        self.assertEqual(
            cfg.euclid.finetune.config, "configs/nn/euclid_clip_p_final_no_stars_z15.yaml"
        )
        self.assertEqual(cfg.euclid.finetune.seed_pairs, SEED_PAIRS)
        self.assertTrue(cfg.euclid.inference)
        assert cfg.euclid.classical is not None
        self.assertTrue(cfg.euclid.classical.enabled)
        self.assertEqual(
            cfg.euclid.classical.config, "configs/nn/euclid_classical_no_stars_z15.yaml"
        )
        self.assertEqual(cfg.euclid.classical.learners, LEARNERS)

    def test_selection_config_freezes_base_sha_and_relative_label_inputs(self) -> None:
        raw = read_yaml(SELECTION_YAML)
        self.assertEqual(raw["model"], "euclid_zmax_selection")
        self.assertEqual(raw["out_dir"], str(RUNS_ROOT / "selection"))
        self.assertEqual(raw["base_selection"], BASE_SELECTION)
        self.assertEqual(raw["expected_sha256"], BASE_SELECTION_SHA256)
        self.assertEqual(raw["zmax"], 1.5)
        self.assertEqual(raw["packet"], "datasets/euclid_q1/packets/dataset.h5")
        self.assertEqual(
            raw["cdfs_labels"], "datasets/euclid_q1/labels/cdfs/cdfs_train.parquet"
        )
        self.assertEqual(
            raw["ho_reference"], "datasets/euclid_q1/labels/reference_phz.parquet"
        )
        self.assertEqual(
            raw["north_labels"], "datasets/euclid_q1/labels/labelled_n_table.parquet"
        )
        self.assertEqual(
            raw["h6_labels"], "datasets/euclid_q1/hetdex/build/h6_labels.parquet"
        )
        expected_extra = {
            name: {
                "labels": f"datasets/euclid_q1/labels/{name}/{name}_labels.parquet",
                "column": "z_ext" if name == "d5" else "z_desi",
            }
            for name in ("d2", "d3", "d4", "d5")
        }
        self.assertEqual(raw["extra_sets"], expected_extra)
        scientific_paths = [
            raw["base_selection"],
            raw["packet"],
            raw["cdfs_labels"],
            raw["ho_reference"],
            raw["north_labels"],
            raw["h6_labels"],
            *(item["labels"] for item in raw["extra_sets"].values()),
        ]
        for path in scientific_paths:
            with self.subTest(path=path):
                self.assertFalse(Path(path).is_absolute())

    def test_fit_dispatches_zmax_selection_to_run_build(self) -> None:
        from photoz.euclid_clip_flow import fit_euclid_stage

        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "selection.yaml"
            config.write_text("model: euclid_zmax_selection\n", encoding="utf-8")
            builder = Mock()
            module = ModuleType("photoz.training.zmax_selection")
            module.__dict__["run_build"] = builder
            with patch.dict(sys.modules, {"photoz.training.zmax_selection": module}):
                try:
                    fit_euclid_stage.fn(str(config))
                except ValueError as exc:
                    self.fail(str(exc))
        builder.assert_called_once_with(config)

    def test_selection_and_pretrain_derived_configs(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_pretrain, run_euclid_selection

        cfg = flow_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.runs_root = root
            with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                run_euclid_selection(cfg.euclid, root)
            fit.assert_called_once()
            selection = generated_yaml(root, "star_selection.yaml")
            self.assertEqual(selection["model"], "euclid_zmax_selection")
            self.assertEqual(selection["out_dir"], str(root / "selection"))
            self.assertEqual(selection["base_selection"], BASE_SELECTION)

            with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                run_euclid_pretrain(cfg.euclid, root)
            self.assertEqual(fit.call_count, 2)
            baseline = read_yaml(ROOT / "configs/nn/euclid_clip_pretrain.yaml")
            for seed in (20261025, 20261026):
                generated = generated_yaml(root, f"clip_1m_{seed}.yaml")
                self.assertEqual(generated["seed"], seed)
                self.assertEqual(generated["out_dir"], str(root / f"clip_1m_{seed}"))
                self.assertEqual(generated["epochs"], baseline["epochs"])
                for key in ("packet", "stage_dir", "store_dir", "shard_dir"):
                    self.assertEqual(generated[key], baseline[key])
                for key in ("star_selection", "selection", "base_selection", "zmax"):
                    self.assertNotIn(key, generated)

    def test_derived_finetune_and_standalone_inference_paths(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_finetune, run_euclid_inference

        cfg = flow_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.runs_root = root
            ft_dir = root / TAG
            with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                run_euclid_finetune(cfg.euclid, root, TAG, ft_dir)
            self.assertEqual(fit.call_count, 6)
            for clip_seed, seed in SEED_PAIRS:
                generated = generated_yaml(root, f"{TAG}_{seed}.yaml")
                self.assertEqual(generated["tag"], TAG)
                self.assertEqual(generated["seed"], seed)
                self.assertEqual(generated["out_dir"], str(ft_dir))
                self.assertEqual(
                    generated["clip_state"], str(root / f"clip_1m_{clip_seed}/clip_state.pt")
                )
                self.assertEqual(
                    generated["star_selection"], str(root / "selection/selection.npz")
                )
            with patch("photoz.euclid_clip_flow.predict_euclid_stage") as predict:
                run_euclid_inference(cfg.euclid, root, TAG, ft_dir)
            predict.assert_called_once()
            inference = generated_yaml(root, f"{TAG}_inference.yaml")
            self.assertEqual(
                inference["star_selection"], str(root / "selection/selection.npz")
            )
            self.assertEqual(
                inference["inference"],
                {
                    "out_dir": str(root / "inference"),
                    "seeds": [seed for _, seed in SEED_PAIRS],
                    "state_dir": str(ft_dir),
                },
            )

    def test_derived_classical_paths(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_classical

        cfg = flow_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.runs_root = root
            ft_dir = root / TAG
            with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                run_euclid_classical(cfg.euclid, root, TAG, ft_dir)
            self.assertEqual(fit.call_count, 5)
            for learner in LEARNERS:
                generated = generated_yaml(root, f"classical_{learner}.yaml")
                self.assertEqual(generated["learner"], learner)
                self.assertEqual(generated["out_dir"], str(root / "classical" / learner))
                self.assertEqual(
                    generated["split_meta"], str(ft_dir / f"{TAG}_20261025.json")
                )
                self.assertEqual(
                    generated["star_selection"], str(root / "selection/selection.npz")
                )

    def test_finetune_and_classical_only_change_recipe_identity_and_paths(self) -> None:
        finetune = read_yaml(FINETUNE_YAML)
        no_stars_finetune = read_yaml(NO_STARS_FINETUNE_YAML)
        self.assertEqual(finetune["tag"], TAG)
        self.assertEqual(finetune["clip_state"], str(RUNS_ROOT / "clip_1m_20261025/clip_state.pt"))
        self.assertEqual(finetune["out_dir"], str(RUNS_ROOT / TAG))
        self.assertEqual(finetune["star_selection"], str(RUNS_ROOT / "selection/selection.npz"))
        for key in ("tag", "clip_state", "out_dir", "star_selection"):
            finetune.pop(key)
            no_stars_finetune.pop(key)
        self.assertEqual(finetune, no_stars_finetune)

        classical = read_yaml(CLASSICAL_YAML)
        no_stars_classical = read_yaml(NO_STARS_CLASSICAL_YAML)
        self.assertEqual(classical["out_dir"], str(RUNS_ROOT / "classical/catboost"))
        self.assertEqual(
            classical["split_meta"], str(RUNS_ROOT / TAG / f"{TAG}_20261025.json")
        )
        self.assertEqual(classical["star_selection"], str(RUNS_ROOT / "selection/selection.npz"))
        for key in ("out_dir", "split_meta", "star_selection"):
            classical.pop(key)
            no_stars_classical.pop(key)
        self.assertEqual(classical, no_stars_classical)

    def test_disabled_report_does_not_build_artifacts(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_report

        cfg = flow_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch("photoz.euclid_clip_flow.report_euclid_stage") as report:
                run_euclid_report(cfg.euclid, root, TAG, root / TAG)
            report.assert_not_called()
            self.assertFalse((root / "report").exists())
            self.assertFalse((root / "configs/report.yaml").exists())
