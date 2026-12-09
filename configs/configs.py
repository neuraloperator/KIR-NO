from dataclasses import dataclass
from configs.schedulers import (
    StepLRFinetuneConfig,
)
from configs.optimizers import (
    AdamFinetuneConfig,
)
from configs.models import (
    NOkVarNetConfig,
    VarNetk3DConfig,
)

from omegaconf import MISSING

from configs.base import (
    DatasetConfig,
    FinetuneTrainerConfig,
    LoggingConfig,
    ModelConfig,
    MultiTrainerConfig,
    OptimizerConfig,
    SchedulerConfig,
    TrainerConfig,
)
from configs.datasets import (
    FlipLMDBVolumeTrainDatasetConfig,
    FlipLMDBVolumeValDatasetConfig,
    LMDBVolumeFinetuneDatasetConfig,
    LMDBVolumeFinetuneValDatasetConfig,
    LMDBVolumeTrainDatasetConfig,
    LMDBVolumeTrainDatasetQuarterConfig,
    LMDBVolumeValDatasetConfig,
    LMDBVolumeValDatasetQuarterConfig,
    SlabDatasetConfig,
)
from configs.models import VarNet4Config, VarNetConfig, NOVarNetConfig, KNOVarNetConfig, KNOCNNVarNetConfig
from configs.optimizers import AdamConfig
from configs.schedulers import StepLRConfig


@dataclass
class Config:
    trainer: TrainerConfig = MISSING
    optimizer: OptimizerConfig = MISSING
    scheduler: SchedulerConfig = MISSING
    logging: LoggingConfig = MISSING
    model: ModelConfig = MISSING
    dataset: DatasetConfig = MISSING


@dataclass
class TestConfig(Config):
    trainer: TrainerConfig = TrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = VarNetConfig()
    dataset: DatasetConfig = SlabDatasetConfig()


@dataclass
class VolumeConfig(Config):
    trainer: TrainerConfig = TrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = VarNetConfig()
    dataset: LMDBVolumeTrainDatasetConfig = LMDBVolumeTrainDatasetConfig()
    val_dataset: LMDBVolumeValDatasetConfig = LMDBVolumeValDatasetConfig()


@dataclass
class MultiVolumeConfig(Config):
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = VarNetConfig()
    dataset: LMDBVolumeTrainDatasetConfig = LMDBVolumeTrainDatasetConfig()
    val_dataset: LMDBVolumeValDatasetConfig = LMDBVolumeValDatasetConfig()


@dataclass
class FlipVolumeConfig(Config):
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = VarNetConfig()
    dataset: FlipLMDBVolumeTrainDatasetConfig = FlipLMDBVolumeTrainDatasetConfig()
    val_dataset: LMDBVolumeValDatasetConfig = LMDBVolumeValDatasetConfig()


@dataclass
class NOVarNetVolumeConfig(Config):
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = NOVarNetConfig()
    dataset: LMDBVolumeTrainDatasetConfig = LMDBVolumeTrainDatasetConfig()
    val_dataset: LMDBVolumeValDatasetConfig = LMDBVolumeValDatasetConfig()


@dataclass
class KNOVarNetVolumeConfig(Config):
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = KNOVarNetConfig()
    dataset: LMDBVolumeTrainDatasetConfig = LMDBVolumeTrainDatasetConfig()
    val_dataset: LMDBVolumeValDatasetConfig = LMDBVolumeValDatasetConfig()


@dataclass
class KNOCNNVarNetVolumeConfig(Config):
    """kNO-only: k-space NO + CNN cascades"""
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = KNOCNNVarNetConfig()
    dataset: LMDBVolumeTrainDatasetConfig = LMDBVolumeTrainDatasetConfig()
    val_dataset: LMDBVolumeValDatasetConfig = LMDBVolumeValDatasetConfig()


# Restored from the pre-consolidation tree (see change_tree.md CT-0009).
# scripts/finetune_volume.py imports these; the consolidated tree dropped them.

@dataclass
class NOVarNetVolumeQuarterConfig(Config):
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = NOVarNetConfig()
    dataset: LMDBVolumeTrainDatasetQuarterConfig = LMDBVolumeTrainDatasetQuarterConfig()
    val_dataset: LMDBVolumeValDatasetQuarterConfig = LMDBVolumeValDatasetQuarterConfig()


@dataclass
class NOkVarNetVolumeConfig(Config):
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = NOkVarNetConfig()
    dataset: LMDBVolumeTrainDatasetConfig = LMDBVolumeTrainDatasetConfig()
    val_dataset: LMDBVolumeValDatasetConfig = LMDBVolumeValDatasetConfig()


@dataclass
class NOkVarNetVolumeQuarterConfig(Config):
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = NOkVarNetConfig()
    dataset: LMDBVolumeTrainDatasetQuarterConfig = LMDBVolumeTrainDatasetQuarterConfig()
    val_dataset: LMDBVolumeValDatasetQuarterConfig = LMDBVolumeValDatasetQuarterConfig()


@dataclass
class VarNetVolumeQuarterConfig(Config):
    trainer: TrainerConfig = MultiTrainerConfig()
    optimizer: OptimizerConfig = AdamConfig()
    scheduler: SchedulerConfig = StepLRConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = VarNetConfig()
    dataset: LMDBVolumeTrainDatasetQuarterConfig = LMDBVolumeTrainDatasetQuarterConfig()
    val_dataset: LMDBVolumeValDatasetQuarterConfig = LMDBVolumeValDatasetQuarterConfig()


@dataclass
class FinetuneNOkVarNetVolumeConfig(Config):
    trainer: TrainerConfig = FinetuneTrainerConfig()
    optimizer: OptimizerConfig = AdamFinetuneConfig()
    scheduler: SchedulerConfig = StepLRFinetuneConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = NOkVarNetConfig()
    dataset: LMDBVolumeFinetuneDatasetConfig = LMDBVolumeFinetuneDatasetConfig()
    val_dataset: LMDBVolumeFinetuneValDatasetConfig = LMDBVolumeFinetuneValDatasetConfig()
    finetune_ckpt_path: str = MISSING


@dataclass
class FinetuneVarNetVolumeConfig(Config):
    trainer: TrainerConfig = FinetuneTrainerConfig()
    optimizer: OptimizerConfig = AdamFinetuneConfig()
    scheduler: SchedulerConfig = StepLRFinetuneConfig()
    logging: LoggingConfig = LoggingConfig()
    model: ModelConfig = VarNetConfig()
    dataset: LMDBVolumeFinetuneDatasetConfig = LMDBVolumeFinetuneDatasetConfig()
    val_dataset: LMDBVolumeFinetuneValDatasetConfig = LMDBVolumeFinetuneValDatasetConfig()
    finetune_ckpt_path: str = MISSING
