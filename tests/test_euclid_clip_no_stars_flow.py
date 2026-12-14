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
LEGACY_FLOW_YAML = ROOT / "configs/flows/euclid_clip_p_final.yaml"
FLOW_YAML = ROOT / "examples/configs/euclid_clip_p_final_no_stars.yaml"
SELECTION_YAML = ROOT / "configs/nn/euclid_star_selection.yaml"
SELECTION = "runs/euclid_clip_p_final_no_stars/selection/selection.npz"
SEED_PAIRS = [
    (20261025, 20261025),
    (20261026, 20261026),
    (20261025, 20261027),
    (20261026, 20261028),
    (20261025, 20261029),
    (20261026, 20261030),
]
LEARNERS = ["catboost", "rf", "annz", "llr", "gam"]


def flow_config(path: Path = FLOW_YAML) -> EuclidClipFlowConfig:
    from lib.config.euclid_clip import EuclidClipFlowConfig

    cfg = load_flow(path, check=True)
    if not isinstance(cfg, EuclidClipFlowConfig):
        raise AssertionError(type(cfg))
    return cfg


def generated_yaml(root: Path, name: str) -> dict:
    raw = yaml.safe_load((root / "configs" / name).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AssertionError(type(raw))
    return raw


class EuclidClipNoStarsFlowTests(TestCase):
    def test_config_check_loads_selection_and_complete_recipe(self) -> None:
        from runtime.pipeline import main

        result = CliRunner().invoke(main, ["--config", str(FLOW_YAML), "--check"])
        self.assertEqual(result.exit_code, 0, result.output)
        cfg = flow_config()
        self.assertEqual(cfg.runs_root, Path("runs/euclid_clip_p_final_no_stars"))
        self.assertIsNotNone(cfg.euclid.selection)
        assert cfg.euclid.selection is not None
        self.assertTrue(cfg.euclid.selection.enabled)
        self.assertEqual(cfg.euclid.selection.config, "configs/nn/euclid_star_selection.yaml")
        assert cfg.euclid.pretrain is not None
        self.assertTrue(cfg.euclid.pretrain.enabled)
        self.assertEqual(cfg.euclid.pretrain.seeds, [20261025, 20261026])
        self.assertTrue(cfg.euclid.finetune.enabled)
        self.assertEqual(
            cfg.euclid.finetune.config, "configs/nn/euclid_clip_p_final_no_stars.yaml"
        )
        self.assertTrue(cfg.euclid.inference)
        assert cfg.euclid.classical is not None
        self.assertTrue(cfg.euclid.classical.enabled)
        self.assertEqual(cfg.euclid.classical.learners, LEARNERS)
        assert cfg.euclid.report is not None
        self.assertTrue(cfg.euclid.report.enabled)
        self.assertEqual(cfg.euclid.report.config, "configs/euclid_q1/report_no_stars.yaml")

    def test_selection_config_matches_schema_and_relative_inputs(self) -> None:
        from photoz.training.star_selection import StarSelectionConfig

        raw = yaml.safe_load(SELECTION_YAML.read_text(encoding="utf-8"))
        cfg = StarSelectionConfig.model_validate(raw)
        self.assertEqual(raw["model"], "euclid_star_selection")
        self.assertEqual(
            raw["feature_bundles"],
            [
                "datasets/euclid_q1/classifier/features_fs.npz",
                "datasets/euclid_q1/classifier/features_n.npz",
            ],
        )
        self.assertEqual(
            cfg.pfinal_state, Path("models/euclid_q1/p_final/P_final_20261025_state.pt")
        )
        self.assertEqual(cfg.normalizers, Path("datasets/euclid_q1/packets/normalizers.json"))
        self.assertEqual(
            cfg.table_descriptor, Path("models/euclid_q1/p_final/table_descriptor.npy")
        )
        self.assertEqual(
            cfg.baseline_meta,
            Path("runs/euclid_clip_p_final/P_final/P_final_20261025.json"),
        )
        for path in (
            cfg.packet,
            cfg.cdfs_packet,
            cfg.ho_packet,
            cfg.normalizers,
            *cfg.feature_bundles,
        ):
            self.assertTrue(str(path).startswith("datasets/euclid_q1/"), path)
        for item in cfg.eval_sets:
            self.assertTrue(str(item.packet).startswith("datasets/euclid_q1/"))

    def test_fit_dispatches_star_selection_to_run_build(self) -> None:
        from photoz.euclid_clip_flow import fit_euclid_stage

        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "selection.yaml"
            config.write_text("model: euclid_star_selection\n", encoding="utf-8")
            builder = Mock()
            module = ModuleType("photoz.training.star_selection")
            module.__dict__["run_build"] = builder
            with patch.dict(sys.modules, {"photoz.training.star_selection": module}):
                fit_euclid_stage.fn(str(config))
        builder.assert_called_once_with(config)

    def test_selection_is_first_and_legacy_order_is_unchanged(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_clip_pipeline

        for path, expected in (
            (
                FLOW_YAML,
                ["selection", "pretrain", "finetune", "inference", "classical", "report"],
            ),
            (
                LEGACY_FLOW_YAML,
                ["pretrain", "finetune", "inference", "classical", "report"],
            ),
        ):
            with self.subTest(path=path.name), TemporaryDirectory() as tmp:
                cfg = flow_config(path)
                cfg.runs_root = Path(tmp)
                names: list[str] = []
                with (
                    patch("photoz.euclid_clip_flow.run_euclid_selection") as selection,
                    patch("photoz.euclid_clip_flow.run_euclid_pretrain") as pretrain,
                    patch("photoz.euclid_clip_flow.run_euclid_finetune") as finetune,
                    patch("photoz.euclid_clip_flow.run_euclid_inference") as inference,
                    patch("photoz.euclid_clip_flow.run_euclid_classical") as classical,
                    patch("photoz.euclid_clip_flow.run_euclid_report") as report,
                ):
                    for mock, name in (
                        (selection, "selection"),
                        (pretrain, "pretrain"),
                        (finetune, "finetune"),
                        (inference, "inference"),
                        (classical, "classical"),
                        (report, "report"),
                    ):
                        mock.side_effect = (
                            lambda *args, name=name, names=names, **kwargs: names.append(name)
                        )
                    run_euclid_clip_pipeline(cfg)
                self.assertEqual(names, expected)
                if path == LEGACY_FLOW_YAML:
                    selection.assert_not_called()

    def test_selection_skips_only_complete_audit_and_npz(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_selection

        for audit_exists, npz_exists, expected_calls in (
            (False, False, 1),
            (True, False, 1),
            (False, True, 1),
            (True, True, 0),
        ):
            with self.subTest(audit=audit_exists, npz=npz_exists), TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = flow_config()
                cfg.runs_root = root
                out_dir = root / "selection"
                out_dir.mkdir(parents=True)
                if audit_exists:
                    (out_dir / "audit.json").write_text('{"status": "complete"}\n')
                if npz_exists:
                    (out_dir / "selection.npz").write_bytes(b"complete selection")
                with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                    run_euclid_selection(cfg.euclid, root)
                self.assertEqual(fit.call_count, expected_calls)
                if expected_calls:
                    generated = generated_yaml(root, "star_selection.yaml")
                    self.assertEqual(generated["out_dir"], str(out_dir))

    def test_six_seed_pairs_and_pretrain_stays_unfiltered(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_pretrain

        cfg = flow_config()
        self.assertEqual(cfg.euclid.finetune.seed_pairs, SEED_PAIRS)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg.runs_root = root
            with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                run_euclid_pretrain(cfg.euclid, root)
            self.assertEqual(fit.call_count, 2)
            for seed in (20261025, 20261026):
                generated = generated_yaml(root, f"clip_1m_{seed}.yaml")
                self.assertEqual(generated["seed"], seed)
                self.assertNotIn("star_selection", generated)
                self.assertNotIn("selection", generated)

    def test_derived_finetune_and_inference_keep_star_selection(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_finetune, run_euclid_inference

        cfg = flow_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ft_dir = root / "P_final_no_stars"
            with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                run_euclid_finetune(cfg.euclid, root, "P_final_no_stars", ft_dir)
            self.assertEqual(fit.call_count, 6)
            for clip_seed, seed in SEED_PAIRS:
                generated = generated_yaml(root, f"P_final_no_stars_{seed}.yaml")
                self.assertEqual(generated["tag"], "P_final_no_stars")
                self.assertEqual(
                    generated["star_selection"], str(root / "selection/selection.npz")
                )
                self.assertEqual(generated["seed"], seed)
                self.assertEqual(
                    generated["clip_state"], str(root / f"clip_1m_{clip_seed}/clip_state.pt")
                )
            with patch("photoz.euclid_clip_flow.predict_euclid_stage") as predict:
                run_euclid_inference(cfg.euclid, root, "P_final_no_stars", ft_dir)
            predict.assert_called_once()
            inference = generated_yaml(root, "P_final_no_stars_inference.yaml")
            self.assertEqual(
                inference["star_selection"], str(root / "selection/selection.npz")
            )
            self.assertEqual(inference["inference"]["seeds"], [seed for _, seed in SEED_PAIRS])

    def test_derived_classical_keeps_star_selection(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_classical

        cfg = flow_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ft_dir = root / "P_final_no_stars"
            with patch("photoz.euclid_clip_flow.fit_euclid_stage") as fit:
                run_euclid_classical(cfg.euclid, root, "P_final_no_stars", ft_dir)
            self.assertEqual(fit.call_count, 5)
            for learner in LEARNERS:
                generated = generated_yaml(root, f"classical_{learner}.yaml")
                self.assertEqual(
                    generated["star_selection"], str(root / "selection/selection.npz")
                )
                self.assertEqual(
                    generated["split_meta"],
                    str(ft_dir / "P_final_no_stars_20261025.json"),
                )

    def test_derived_report_keeps_selection_and_fixed_baseline(self) -> None:
        from photoz.euclid_clip_flow import run_euclid_report

        cfg = flow_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ft_dir = root / "P_final_no_stars"
            with patch("photoz.euclid_clip_flow.report_euclid_stage") as report:
                run_euclid_report(cfg.euclid, root, "P_final_no_stars", ft_dir)
            report.assert_called_once()
            generated = generated_yaml(root, "report.yaml")
        self.assertEqual(generated["tag"], "P_final_no_stars")
        self.assertEqual(
            generated["star_selection"], str(root / "selection/selection.npz")
        )
        self.assertEqual(generated["baseline_tag"], "P_final")
        self.assertEqual(generated["baseline_pred_dir"], "runs/euclid_clip_p_final/inference")
        self.assertEqual(
            generated["baseline_meta_dir"], "runs/euclid_clip_p_final/P_final"
        )
        self.assertEqual(generated["seeds"], [seed for _, seed in SEED_PAIRS])
        self.assertEqual(generated["learners"], LEARNERS)
