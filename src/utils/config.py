"""Dataclass-based configuration objects for SURE.

Configs are loaded from YAML (see ``configs/default.yaml``) and converted
to typed dataclasses, which makes downstream code easier to reason about
and keeps the hyperparameter surface explicit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass
class ExperimentConfig:
    name: str = "sure_default"
    seed: int = 0
    output_dir: str = "/content/drive/MyDrive/SURE_Results"


@dataclass
class DataConfig:
    dataset: str = "PACS"
    data_dir: str = "./data"
    test_envs: List[int] = field(default_factory=lambda: [3])
    holdout_fraction: float = 0.2


@dataclass
class ModelConfig:
    backbone: str = "vit_base_patch16_clip_224"
    pretrained: bool = True
    num_classes: int = 7


@dataclass
class TrainConfig:
    steps: int = 5001
    checkpoint_freq: int = 100
    batch_size: int = 32
    lr: float = 5e-5
    weight_decay: float = 0.05
    optimizer: str = "adamw"


@dataclass
class SUREConfig:
    gate_type: str = "bilinear"
    gate_layers: List[int] = field(default_factory=lambda: [11])
    gate_alpha: float = 0.15
    gate_lr: float = 1e-4
    lambda_fishr_edge: float = 0.1
    lambda_coverage: float = 0.01
    entropy_floor: float = 2.0
    eps: float = 1e-8


@dataclass
class ERMPlusConfig:
    mpa_decay: float = 0.999
    mpa_start_step: int = 1000


@dataclass
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sure: SUREConfig = field(default_factory=SUREConfig)
    erm_plus: ERMPlusConfig = field(default_factory=ERMPlusConfig)
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_hparams(self) -> Dict[str, Any]:
        """Flatten relevant fields into a DomainBed-style hparams dict."""
        return {
            "lr": self.train.lr,
            "weight_decay": self.train.weight_decay,
            "batch_size": self.train.batch_size,
            "gate_layers": self.sure.gate_layers,
            "gate_alpha": self.sure.gate_alpha,
            "gate_lr": self.sure.gate_lr,
            "lambda_fishr": self.sure.lambda_fishr_edge,
            "lambda_cov": self.sure.lambda_coverage,
            "entropy_floor": self.sure.entropy_floor,
            "mpa_decay": self.erm_plus.mpa_decay,
            "mpa_start_step": self.erm_plus.mpa_start_step,
        }


def load_config(path: Path | str) -> Config:
    """Load a :class:`Config` from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    def _build(cls, section: Optional[Dict[str, Any]]):
        if section is None:
            return cls()
        return cls(**{k: v for k, v in section.items() if k in cls.__annotations__})

    return Config(
        experiment=_build(ExperimentConfig, raw.get("experiment")),
        data=_build(DataConfig, raw.get("data")),
        model=_build(ModelConfig, raw.get("model")),
        train=_build(TrainConfig, raw.get("train")),
        sure=_build(SUREConfig, raw.get("sure")),
        erm_plus=_build(ERMPlusConfig, raw.get("erm_plus")),
        seeds=raw.get("seeds", [0, 1, 2]),
    )
