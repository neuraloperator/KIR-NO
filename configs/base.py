from dataclasses import dataclass

import torch
from omegaconf import MISSING


@dataclass
class TrainerConfig:
    max_epochs: int = 200
    accelerator: str = "gpu"
    devices: int = 1
    num_nodes: int = 1
    precision: str = "32-true"
    strategy: str = "ddp"


# TODO: move this to own file
@dataclass
class MultiTrainerConfig(TrainerConfig):
    max_epochs: int = 200
    accelerator: str = "gpu"
    devices: int = 1
    num_nodes: int = 4
    precision: str = "32-true"
    strategy: str = "ddp"


@dataclass
class OptimizerConfig:
    _target_: str = MISSING
    lr: float = 1e-4
    weight_decay: float = 1e-5


@dataclass
class SchedulerConfig:
    _target_: str = MISSING


@dataclass
class LoggingConfig:
    project: str = "mri3d"
    name: str = "default"


@dataclass
class ModelConfig:
    _target_: str = MISSING


@dataclass
class DatasetConfig:
    _target_: str = MISSING
    base_dir: str = MISSING
    echo: int = 1
    scale: float = 1.0
    dtype: str = "complex64"
    batch_size: int = 2
    num_workers: int = 4
    mask_seed: int = 999


# Restored from the pre-consolidation tree (see change_tree.md CT-0009).
# scripts/finetune_volume.py imports these; the consolidated tree dropped them.

@dataclass
class FinetuneTrainerConfig(TrainerConfig):
    max_epochs: int = 15
    accelerator: str = "gpu"
    devices: int = 1
    num_nodes: int = 4
    precision: str = "32-true"
    strategy: str = "ddp"
