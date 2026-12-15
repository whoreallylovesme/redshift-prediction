from __future__ import annotations

import json
import sys
from pathlib import Path

from teddy_happy_testcase import TeddyHappyTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python_sh.run_teddy_image_baselines_owner import run_owner


def _fake_runner(path: Path) -> None:
    path.write_text(
        """from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("command")
parser.add_argument("--config", required=True, type=Path)
args = parser.parse_args()
config = json.loads(args.config.read_text())
model = config["model"]
with Path(config["order_path"]).open("a") as stream:
    stream.write(model + "\\n")
if config.get("fail"):
    sys.exit(7)
run_dir = Path(config["output_root"]) / model
(run_dir / "weights").mkdir(parents=True)
(run_dir / "predictions").mkdir()
(run_dir / "fit_summary.json").write_text(json.dumps({"status": "FIT_COMPLETE"}))
(run_dir / "run_summary.json").write_text(json.dumps({"status": "COMPLETE"}))
for split in "BCD":
    (run_dir / "predictions" / f"teddy_{split}.parquet").write_bytes(b"prediction")
"""
    )


def _config(root: Path, model: str, fail: bool = False) -> Path:
    path = root / f"{model}.json"
    path.write_text(
        json.dumps(
            {
                "model": model,
                "output_root": str(root / "outputs"),
                "order_path": str(root / "order.txt"),
                "fail": fail,
            }
        )
    )
    return path


class TeddyImageOwnerTests(TeddyHappyTestCase):
    def test_owner_runs_children_sequentially_and_closes_receipts(self) -> None:
        runner = self.tmp_path / "fake_runner.py"
        _fake_runner(runner)
        configs = [_config(self.tmp_path, model) for model in ("efficientnet_b0", "vit_tiny")]

        exit_code = run_owner(
            runner=runner,
            configs=configs,
            receipt_root=self.tmp_path / "receipts",
            log_root=self.tmp_path / "logs",
            attempt="test_v1",
            minimum_free_bytes=0,
        )

        assert exit_code == 0
        assert (self.tmp_path / "order.txt").read_text().splitlines() == [
            "efficientnet_b0",
            "vit_tiny",
        ]
        terminal = json.loads((self.tmp_path / "receipts/test_v1_owner_terminal.json").read_text())
        assert terminal["status"] == "COMPLETE"
        assert terminal["exit_code"] == 0
        for model in ("efficientnet_b0", "vit_tiny"):
            receipt = json.loads(
                (self.tmp_path / f"receipts/test_v1_{model}_child_terminal.json").read_text()
            )
            assert receipt["status"] == "COMPLETE"
            assert receipt["exit_code"] == 0
            assert receipt["owner_pid"] == terminal["owner_pid"]

    def test_owner_stops_after_failed_child_without_retry(self) -> None:
        runner = self.tmp_path / "fake_runner.py"
        _fake_runner(runner)
        configs = [
            _config(self.tmp_path, "efficientnet_b0"),
            _config(self.tmp_path, "vit_tiny", fail=True),
            _config(self.tmp_path, "capsnet6ch"),
        ]

        exit_code = run_owner(
            runner=runner,
            configs=configs,
            receipt_root=self.tmp_path / "receipts",
            log_root=self.tmp_path / "logs",
            attempt="test_v2",
            minimum_free_bytes=0,
        )

        assert exit_code == 7
        assert (self.tmp_path / "order.txt").read_text().splitlines() == [
            "efficientnet_b0",
            "vit_tiny",
        ]
        terminal = json.loads((self.tmp_path / "receipts/test_v2_owner_terminal.json").read_text())
        assert terminal["status"] == "FAILED"
        assert terminal["exit_code"] == 7
        failed = json.loads(
            (self.tmp_path / "receipts/test_v2_vit_tiny_child_terminal.json").read_text()
        )
        assert failed["status"] == "FAILED"
        assert failed["exit_code"] == 7
        assert not (self.tmp_path / "receipts/test_v2_capsnet6ch_child_terminal.json").exists()
