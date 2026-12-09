from dataclasses import dataclass
from configs.base import SchedulerConfig


@dataclass
class ReduceLROnPlateauConfig(SchedulerConfig):
    _target_: str = "torch.optim.lr_scheduler.ReduceLROnPlateau"
    mode: str = "min"
    factor: float = 0.5
    patience: int = 10
    verbose: bool = True
    min_lr: float = 1e-8


@dataclass
class CosineAnnealingLRConfig(SchedulerConfig):
    _target_: str = "torch.optim.lr_scheduler.CosineAnnealingLR"
    T_max: int = 100
    eta_min: float = 1e-8


@dataclass
class StepLRConfig(SchedulerConfig):
    _target_: str = "torch.optim.lr_scheduler.StepLR"
    step_size: int = 30
    gamma: float = 0.1


@dataclass
class ExponentialLRConfig(SchedulerConfig):
    _target_: str = "torch.optim.lr_scheduler.ExponentialLR"
    gamma: float = 0.95


# Restored from the pre-consolidation tree (see change_tree.md CT-0009).
# scripts/finetune_volume.py imports these; the consolidated tree dropped them.

@dataclass
class StepLRFinetuneConfig(SchedulerConfig):
    _target_: str = "torch.optim.lr_scheduler.StepLR"
    step_size: int = 15
    gamma: float = 0.8
