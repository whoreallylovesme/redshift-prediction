from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class EuclidStage(BaseModel):
    config: str
    enabled: bool = True


class EuclidPretrainStage(EuclidStage):
    seeds: list[int] = Field(default_factory=list)


class EuclidFinetuneStage(EuclidStage):
    seed_pairs: list[tuple[int, int]]
    clip_root: str | None = None
    out_dir: str | None = None


class EuclidClassicalStage(EuclidStage):
    learners: list[str] = Field(default_factory=list)


class EuclidFlowConfig(BaseModel):
    selection: EuclidStage | None = None
    pretrain: EuclidPretrainStage | None = None
    finetune: EuclidFinetuneStage
    inference: bool = True
    classical: EuclidClassicalStage | None = None
    report: EuclidStage | None = None


class EuclidClipFlowConfig(BaseModel):
    pipeline: Literal["euclid_clip"]
    runs_root: Path
    euclid: EuclidFlowConfig
    workers: int | None = None
    tracking_uri: str | None = None

    @model_validator(mode="after")
    def serial_execution(self) -> EuclidClipFlowConfig:
        if self.workers not in (None, 1):
            raise ValueError("The historical P_final flow uses serial execution")
        if not self.euclid.finetune.seed_pairs:
            raise ValueError("euclid_clip pipeline requires fine-tune seed pairs")
        return self
