from dataclasses import dataclass, field
from typing import Literal
from omegaconf import MISSING
from configs.base import DatasetConfig


BASE_DIR = MISSING

@dataclass
class SlabDatasetConfig(DatasetConfig):
    _target_: str = "data.skmtea.SlabDataset"
    base_dir: str = BASE_DIR
    slab_size: int = 20
    slab_overlap: int = 10
    mask_type: str = "gaussian"  # gaussian
    mask_acceleration: list[int] = field(default_factory=lambda: [4])
    mask_stds_x: list[float] = field(default_factory=lambda: [128.0])
    mask_stds_y: list[float] = field(default_factory=lambda: [50.0])


@dataclass
class LMDBVolumeTrainDatasetConfig():
    _target_: str = "data.skmtea.LMDBVolumeDataset"
    root_dir: str = MISSING
    norm_constant: float = 3e7
    batch_size: int = 1
    num_workers: int = 4

@dataclass
class LMDBVolumeValDatasetConfig():
    _target_: str = "data.skmtea.LMDBVolumeDataset"
    root_dir: str = MISSING
    norm_constant: float = 3e7
    batch_size: int = 1
    num_workers: int = 4

@dataclass
class FlipLMDBVolumeTrainDatasetConfig():
    _target_: str = "data.skmtea.FlipLMDBVolumeDataset"
    root_dir: str = MISSING
    norm_constant: float = 3e7
    batch_size: int = 1
    num_workers: int = 4
    axes: list[int] = field(default_factory=lambda: [0])

@dataclass
class FlipLMDBVolumeValDatasetConfig():
    _target_: str = "data.skmtea.FlipLMDBVolumeDataset"
    root_dir: str = MISSING
    norm_constant: float = 3e7
    batch_size: int = 1
    num_workers: int = 4
    axes: list[int] = field(default_factory=lambda: [0])


# Restored from the pre-consolidation tree (see change_tree.md CT-0009).
# scripts/finetune_volume.py imports these; the consolidated tree dropped them.

@dataclass
class LMDBVolumeFinetuneDatasetConfig():
    _target_: str = "data.skmtea.LMDBVolumeDataset"
    root_dir: str = MISSING
    norm_constant: float = 3e7
    batch_size: int = 1
    num_workers: int = 4


@dataclass
class LMDBVolumeFinetuneValDatasetConfig():
    _target_: str = "data.skmtea.LMDBVolumeDataset"
    root_dir: str = MISSING
    norm_constant: float = 3e7
    batch_size: int = 1
    num_workers: int = 4


@dataclass
class LMDBVolumeTrainDatasetQuarterConfig():
    _target_: str = "data.skmtea.LMDBVolumeDataset"
    root_dir: str = MISSING
    norm_constant: float = 3e7
    batch_size: int = 1
    num_workers: int = 4


@dataclass
class LMDBVolumeValDatasetQuarterConfig():
    _target_: str = "data.skmtea.LMDBVolumeDataset"
    root_dir: str = MISSING
    norm_constant: float = 3e7
    batch_size: int = 1
    num_workers: int = 4
