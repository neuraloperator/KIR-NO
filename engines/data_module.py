import pytorch_lightning as pl
from torch.utils.data import DataLoader
import hydra


class LMDBDataModule(pl.LightningDataModule):
    def __init__(self, train_dataset_cfg, val_dataset_cfg):
        super().__init__()
        self.train_dataset_cfg = train_dataset_cfg
        self.val_dataset_cfg = val_dataset_cfg
        self.train_dataset = None
        self.val_dataset = None

    def setup(self, stage=None):
        self.train_dataset = hydra.utils.instantiate(self.train_dataset_cfg)
        self.val_dataset = hydra.utils.instantiate(self.val_dataset_cfg)

    def train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Train dataset not initialized")
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_dataset_cfg.batch_size,
            shuffle=True,
            num_workers=self.train_dataset_cfg.num_workers,
            pin_memory=True,
            drop_last=True
        )

    def val_dataloader(self):
        if self.val_dataset is None:
            raise ValueError("Validation dataset not initialized")
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_dataset_cfg.batch_size,
            shuffle=False,
            num_workers=self.val_dataset_cfg.num_workers,
            pin_memory=True,
            drop_last=False
        )