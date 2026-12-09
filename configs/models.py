from dataclasses import dataclass
from omegaconf import MISSING

from .base import ModelConfig


@dataclass
class VarNetConfig(ModelConfig):
    _target_: str = "models.varnet3d.VarNet3d"
    num_cascades: int = 1
    chans: int = 18
    pools: int = 4


@dataclass
class VarNet4Config(ModelConfig):
    _target_: str = "models.varnet3d.VarNet3d"
    num_cascades: int = 4
    chans: int = 18
    pools: int = 4


@dataclass
class NOVarNetConfig(ModelConfig):
    _target_: str = "models.no_varnet3d.NOVarnet3D"
    num_cascades: int = 1
    chans: int = 18
    pools: int = 4
    kernel_shape: tuple[int, int, int] = (3, 3, 3)
    radius_cutoff: float = 0.01



@dataclass
class KNOVarNetConfig(ModelConfig):
    _target_: str = "models.kirno.NOkVarnet3D"
    num_cascades: int = 1
    chans: int = 18
    pools: int = 4
    kernel_shape: tuple[int, int, int] = (6, 6, 6)
    radius_cutoff: float = 0.02
    basis_type: str = "morlet3d"
    in_shape: tuple[int, int, int] = MISSING

@dataclass
class KNOCNNVarNetConfig(ModelConfig):
    _target_: str = "models.kno_cnn_varnet3d.KNOCNNVarnet3D"
    num_cascades: int = 1
    chans: int = 18
    pools: int = 4
    kernel_shape: tuple[int, int, int] = (12, 12, 12)
    radius_cutoff: float = 0.04
    basis_type: str = "piecewise_linear3d"


# Restored from the pre-consolidation tree (see change_tree.md CT-0009).
# scripts/finetune_volume.py imports these; the consolidated tree dropped them.

@dataclass
class NOkVarNetConfig(ModelConfig):
    _target_: str = "models.no_k_varnet3d.NOkVarnet3D"
    num_cascades: int = 4
    sens_chans: int = 8
    sens_pools: int = 4
    chans: int = 18
    pools: int = 4
    kernel_shape: tuple[int, int, int] = (3, 3, 3)
    radius_cutoff: float = 0.05
    reduction_method: str = "rss"
    skip_method: str = "add"
    use_provided_maps: bool = True
    basis_type: str = "morlet3d"


@dataclass
class VarNetk3DConfig(ModelConfig):
    _target_: str = "models.varnetk3d.VarNetk3d"
    num_cascades: int = 4
    sens_chans: int = 8
    sens_pools: int = 4
    chans: int = 18
    pools: int = 4
    use_provided_maps: bool = True
