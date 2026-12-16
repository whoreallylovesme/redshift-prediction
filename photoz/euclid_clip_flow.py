from __future__ import annotations

from pathlib import Path

import yaml
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from lib.config.euclid_clip import EuclidClipFlowConfig, EuclidFlowConfig
from lib.utils.log import get_logger
from lib.utils.utils import load_yaml

logger = get_logger()


@task(cache_policy=NO_CACHE)
def fit_euclid_stage(config: str) -> None:
    raw = load_yaml(config)
    if not isinstance(raw, dict):
        raise ValueError(f"{config} must be a YAML mapping")
    model = raw.get("model")
    if model == "euclid_star_selection":
        from photoz.training.star_selection import run_build

        run_build(Path(config))
        return
    if model == "euclid_zmax_selection":
        from photoz.training.zmax_selection import run_build

        run_build(Path(config))
        return
    if model == "euclid_clip_pretrain":
        from photoz.training.euclid_clip_pretrain import run_train
    elif model == "euclid_clip":
        from photoz.training.euclid_clip_finetune import run_train
    elif model == "euclid_classical":
        from photoz.training.euclid_classical import run_train
    else:
        raise ValueError(f"Unsupported Euclid model: {model}")
    run_train(Path(config))


@task(cache_policy=NO_CACHE)
def predict_euclid_stage(config: str) -> None:
    from photoz.methods.euclid_clip import run_inference

    run_inference(Path(config))


@task(cache_policy=NO_CACHE)
def report_euclid_stage(config: str) -> None:
    from photoz.euclid_report import build_report

    build_report(Path(config))


def derived_config(base: str, out: Path, **overrides: object) -> str:
    raw = load_yaml(base)
    if not isinstance(raw, dict):
        raise ValueError(f"{base} must be a YAML mapping")
    raw.update(overrides)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return str(out)


def selection_overrides(euclid: EuclidFlowConfig, runs_root: Path) -> dict[str, str]:
    if euclid.selection is None or not euclid.selection.enabled:
        return {}
    return {"star_selection": str(runs_root / "selection" / "selection.npz")}


def run_euclid_selection(euclid: EuclidFlowConfig, runs_root: Path) -> None:
    stage = euclid.selection
    if stage is None or not stage.enabled:
        return
    out_dir = runs_root / "selection"
    selection_path = out_dir / "selection.npz"
    audit_path = out_dir / "audit.json"
    if selection_path.exists() and audit_path.exists():
        logger.info("[euclid] selection: %s and %s exist, skipped", selection_path, audit_path)
        return
    config = derived_config(
        stage.config,
        runs_root / "configs" / "star_selection.yaml",
        out_dir=str(out_dir),
    )
    fit_euclid_stage(config)


def run_euclid_pretrain(euclid: EuclidFlowConfig, runs_root: Path) -> None:
    from photoz.training.euclid_clip_pretrain import STATE_NAME

    stage = euclid.pretrain
    if stage is None or not stage.enabled:
        return
    seeds = stage.seeds or sorted({clip_seed for clip_seed, _ in euclid.finetune.seed_pairs})
    for seed in seeds:
        out_dir = runs_root / f"clip_1m_{seed}"
        if (out_dir / STATE_NAME).exists():
            logger.info("[euclid] pretrain seed %d: %s exists, skipped", seed, out_dir / STATE_NAME)
            continue
        config = derived_config(
            stage.config,
            runs_root / "configs" / f"clip_1m_{seed}.yaml",
            seed=seed,
            out_dir=str(out_dir),
        )
        fit_euclid_stage(config)


def run_euclid_finetune(euclid: EuclidFlowConfig, runs_root: Path, tag: str, ft_dir: Path) -> None:
    from photoz.training.euclid_clip_pretrain import STATE_NAME

    stage = euclid.finetune
    if not stage.enabled:
        return
    clip_root = Path(stage.clip_root) if stage.clip_root else runs_root
    for clip_seed, seed in stage.seed_pairs:
        meta = ft_dir / f"{tag}_{seed}.json"
        if meta.exists():
            logger.info("[euclid] fine-tune seed %d: %s exists, skipped", seed, meta)
            continue
        config = derived_config(
            stage.config,
            runs_root / "configs" / f"{tag}_{seed}.yaml",
            seed=seed,
            clip_state=str(clip_root / f"clip_1m_{clip_seed}" / STATE_NAME),
            out_dir=str(ft_dir),
            **selection_overrides(euclid, runs_root),
        )
        fit_euclid_stage(config)


def run_euclid_inference(euclid: EuclidFlowConfig, runs_root: Path, tag: str, ft_dir: Path) -> None:
    if not euclid.inference:
        return
    pred_dir = runs_root / "inference"
    seeds = [
        seed
        for _, seed in euclid.finetune.seed_pairs
        if not (pred_dir / f"{tag}_{seed}_pred.npz").exists()
    ]
    if not seeds:
        logger.info("[euclid] inference: every prediction in %s exists, skipped", pred_dir)
        return
    config = derived_config(
        euclid.finetune.config,
        runs_root / "configs" / f"{tag}_inference.yaml",
        inference={"out_dir": str(pred_dir), "seeds": seeds, "state_dir": str(ft_dir)},
        **selection_overrides(euclid, runs_root),
    )
    predict_euclid_stage(config)


def run_euclid_classical(euclid: EuclidFlowConfig, runs_root: Path, tag: str, ft_dir: Path) -> None:
    stage = euclid.classical
    if stage is None or not stage.enabled:
        return
    split_meta = ft_dir / f"{tag}_{euclid.finetune.seed_pairs[0][1]}.json"
    for learner in stage.learners:
        out_dir = runs_root / "classical" / learner
        if (out_dir / "complete.json").exists():
            logger.info("[euclid] classical %s: %s is complete, skipped", learner, out_dir)
            continue
        config = derived_config(
            stage.config,
            runs_root / "configs" / f"classical_{learner}.yaml",
            learner=learner,
            out_dir=str(out_dir),
            split_meta=str(split_meta),
            **selection_overrides(euclid, runs_root),
        )
        fit_euclid_stage(config)


def run_euclid_report(euclid: EuclidFlowConfig, runs_root: Path, tag: str, ft_dir: Path) -> None:
    stage = euclid.report
    if stage is None or not stage.enabled:
        return
    out_dir = runs_root / "report"
    if (out_dir / "facts.json").exists() and (out_dir / "report.html").exists():
        logger.info("[euclid] report: %s exists, skipped", out_dir)
        return
    pairs = euclid.finetune.seed_pairs
    clip_root = Path(euclid.finetune.clip_root) if euclid.finetune.clip_root else runs_root
    overrides: dict[str, object] = {
        "tag": tag,
        "seeds": [seed for _, seed in pairs],
        "meta_dir": str(ft_dir),
        "pred_dir": str(runs_root / "inference" if euclid.inference else ft_dir),
        "clip_dir": str(clip_root),
        "clip_seeds": sorted({clip_seed for clip_seed, _ in pairs}),
        "out_dir": str(out_dir),
    }
    if euclid.classical is not None:
        overrides["classical_dir"] = str(runs_root / "classical")
        overrides["learners"] = euclid.classical.learners
    overrides.update(selection_overrides(euclid, runs_root))
    config = derived_config(stage.config, runs_root / "configs" / "report.yaml", **overrides)
    report_euclid_stage(config)


def run_euclid_clip_pipeline(config: EuclidClipFlowConfig) -> None:
    from photoz.training.euclid_clip_finetune import load_config

    euclid = config.euclid
    runs_root = config.runs_root
    tag = load_config(Path(euclid.finetune.config)).tag
    ft_dir = Path(euclid.finetune.out_dir) if euclid.finetune.out_dir else runs_root / tag
    if euclid.selection is not None:
        run_euclid_selection(euclid, runs_root)
    run_euclid_pretrain(euclid, runs_root)
    run_euclid_finetune(euclid, runs_root, tag, ft_dir)
    run_euclid_inference(euclid, runs_root, tag, ft_dir)
    run_euclid_classical(euclid, runs_root, tag, ft_dir)
    run_euclid_report(euclid, runs_root, tag, ft_dir)


@flow(name="euclid-clip-p-final")
def run_euclid_clip_flow(config: EuclidClipFlowConfig) -> Path:
    run_euclid_clip_pipeline(config)
    return config.runs_root / "report"
