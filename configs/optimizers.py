from dataclasses import dataclass
from configs.base import OptimizerConfig


@dataclass
class AdamConfig(OptimizerConfig):
    _target_: str = "torch.optim.Adam"
    lr: float = 1e-4
    weight_decay: float = 1e-5
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8


@dataclass
class AdamWConfig(OptimizerConfig):
    _target_: str = "torch.optim.AdamW"
    lr: float = 1e-4
    weight_decay: float = 1e-5
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8


@dataclass
class SGDConfig(OptimizerConfig):
    _target_: str = "torch.optim.SGD"
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 1e-4


# Restored from the pre-consolidation tree (see change_tree.md CT-0009).
# scripts/finetune_volume.py imports these; the consolidated tree dropped them.

@dataclass
class AdamFinetuneConfig(OptimizerConfig):
    _target_: str = "torch.optim.Adam"
    lr: float = 5e-6
    weight_decay: float = 1e-5
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
