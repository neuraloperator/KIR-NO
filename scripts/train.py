"""
Training script for volume-based MRI reconstruction using PyTorch Lightning.
"""

import os
import sys

import hydra
import pytorch_lightning as pl
import os as _os_seed
_seed = int(_os_seed.environ.get("SEED", "42"))
pl.seed_everything(_seed, workers=True)
print(f'[train_volume] SEED = {_seed}')
import torch
# Patch torch.load to ignore PyTorch 2.6+ weights_only=True default;
# our ckpts contain omegaconf DictConfig which fails with weights_only=True.
_orig_torch_load = torch.load
def _patched_load(*a, **k):
    k["weights_only"] = False  # force override (PL passes True explicitly)
    return _orig_torch_load(*a, **k)
torch.load = _patched_load
import torch.distributed as dist
import torch.nn as nn
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy

from configs.configs import Config, KNOVarNetVolumeConfig
from engines.data_module import LMDBDataModule
from engines.lightning_module import SlabReconstructionModule


class _RankAwareDDPStrategy(DDPStrategy):
    """DDPStrategy whose checkpoint file I/O is gated on the true MPI rank."""

    def __init__(self, *args, mpi_rank: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._mpi_rank = mpi_rank

    @property
    def distributed_sampler_kwargs(self):
        """Shard the training set by the true MPI rank when DDP_SHARD_FIX=1."""
        kwargs = super().distributed_sampler_kwargs
        if os.environ.get("DDP_SHARD_FIX", "0") == "1":
            kwargs = dict(kwargs)
            kwargs["rank"] = self._mpi_rank
            print(f"[shard] DDP_SHARD_FIX: rank {self._mpi_rank} takes shard "
                  f"{self._mpi_rank}/{kwargs['num_replicas']}", flush=True)
        return kwargs

    def save_checkpoint(self, checkpoint, filepath, storage_options=None) -> None:
        if self._mpi_rank == 0:
            super().save_checkpoint(checkpoint, filepath, storage_options=storage_options)

    def remove_checkpoint(self, filepath) -> None:
        if self._mpi_rank != 0:
            return
        try:
            super().remove_checkpoint(filepath)
        except FileNotFoundError:
            print(f"[ckpt] already gone, skipping eviction: {filepath}", flush=True)


def _log_effective_disco_config(model: nn.Module) -> None:
    """Print the DISCO settings the built model actually holds."""
    shapes = {tuple(m.in_shape) for m in model.modules() if hasattr(m, "in_shape")}
    kernels = {tuple(m.kernel_shape) for m in model.modules() if hasattr(m, "kernel_shape")}
    if not shapes and not kernels:
        return
    print(f"[disco ] effective in_shape={sorted(shapes)} kernel_shape={sorted(kernels)}", flush=True)

    # radius_cutoff is a proportion of the grid, so the same value is a different operator on
    # a different grid. A layer can discretise to few taps -- or none -- and still train and
    # load without error, so report the realised support rather than the requested cutoff.
    taps = [int((m.local_filter_matrix.to_dense() if m.local_filter_matrix.is_sparse
                 else m.local_filter_matrix).abs().gt(0).sum())
            for m in model.modules() if hasattr(m, "local_filter_matrix")]
    if taps:
        print(f"[disco ] filter taps per layer: min={min(taps)} max={max(taps)} "
              f"over {len(taps)} layers", flush=True)


def _maybe_apply_gradient_checkpointing(model: nn.Module) -> int:
    """If env GRADIENT_CHECKPOINTING=1, wrap each cascade's forward with torch.utils.checkpoint.
    No-op when env var is unset — existing jobs keep current behavior unchanged.
    Returns the number of modules wrapped (for logging)."""
    if os.environ.get("GRADIENT_CHECKPOINTING", "0") != "1":
        return 0
    from torch.utils.checkpoint import checkpoint as _ckpt

    def _wrap(module: nn.Module) -> None:
        orig_fwd = module.forward
        def fwd(*a, **kw):
            return _ckpt(orig_fwd, *a, use_reentrant=False, **kw)
        module.forward = fwd

    n = 0
    # Image-space iNO cascades (NOkVarnet3D / NOVarnet3D / VarNet3d)
    cas = getattr(model, "cascades", None)
    if cas is not None:
        for c in cas:
            _wrap(c); n += 1
    # k-space NO head (NOkVarnet3D / KNOCNNVarnet3D)
    kno = getattr(model, "kno", None)
    if kno is not None:
        _wrap(kno); n += 1
    # Sensitivity-map estimation U-Net (heaviest single forward)
    sme = getattr(model, "sens_net", None) or getattr(model, "sme", None)
    if sme is not None:
        _wrap(sme); n += 1
    return n


cs = ConfigStore.instance()
cs.store(name="kno:default", node=KNOVarNetVolumeConfig)


@hydra.main(version_base=None, config_name="default")
def train(cfg: Config):
    """Main training function."""

    # Set up environment variables if in MPI (similar to test file)
    if 'OMPI_COMM_WORLD_RANK' in os.environ:
        rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
        size = int(os.environ['OMPI_COMM_WORLD_SIZE'])
        local_rank = int(os.environ['OMPI_COMM_WORLD_LOCAL_RANK'])
        
        os.environ['RANK'] = str(rank)
        os.environ['WORLD_SIZE'] = str(size)
        os.environ['LOCAL_RANK'] = str(local_rank)
        
        # Set master address and port
        if rank == 0:
            import socket
            master_addr = socket.gethostname()
            os.environ['MASTER_ADDR'] = master_addr
            print(f"Rank {rank}: Master address: {master_addr}")
        else:
            # For rank 1, use rank 0's hostname
            slurm_node = os.environ.get("SLURMD_NODENAME", "localhost")
            master_addr = f"{slurm_node}.vista.tacc.utexas.edu"
            os.environ['MASTER_ADDR'] = master_addr
            print(f"Rank {rank}: Master address: {master_addr}")
        
        os.environ.setdefault('MASTER_PORT', '12355')
        
        print(f"Set environment: RANK={rank}, WORLD_SIZE={size}, LOCAL_RANK={local_rank}")
        
        # MANUALLY initialize distributed before Lightning
        print(f"Rank {rank}: Manually initializing distributed...")
        dist.init_process_group(
            backend='nccl',
            rank=rank,
            world_size=size,
            init_method='env://'
        )
        print(f"Rank {rank}: Distributed initialized successfully!")
        
        # Set device
        torch.cuda.set_device(local_rank)
        print(f"Rank {rank}: CUDA device set to {local_rank}")
    else:
        print(
            "\nERROR: This script must be run using an MPI launcher like `ibrun` or `mpirun`.\n"
        )
        sys.exit(1)

    print(f"Rank {rank}: Setting up logger and configuration...")
    logger = None
    if rank == 0:
        # Allow custom run name via environment variable, fallback to SLURM_JOB_ID, then config name
        run_name = os.environ.get("RUN_NAME") or os.environ.get("SLURM_JOB_ID") or cfg.logging.name

        logger = WandbLogger(
            entity=os.environ.get("WANDB_ENTITY", None),
            project=cfg.logging.project, name=run_name, log_model=False
        )

        # Log the Hydra configuration
        logger.experiment.config.update(OmegaConf.to_container(cfg, resolve=True))

        # Log specified SLURM environment variables
        slurm_vars_to_log = [
            "SLURM_JOB_ID",
            "SLURM_JOB_USER",
            "SLURM_JOB_NUM_NODES",
            "SLURM_JOB_PARTITION",
            "SLURM_JOB_NODELIST",
            "SLURM_JOB_ACCOUNT",
            "SLURM_JOB_CPUS_PER_NODE",
        ]
        slurm_info = {key: os.environ.get(key, "N/A") for key in slurm_vars_to_log}
        logger.experiment.config.update({"slurm_info": slurm_info})

    # Use the same run name logic for checkpoint directory
    run_name = os.environ.get("RUN_NAME") or os.environ.get("SLURM_JOB_ID") or "default"
    checkpoint_dir = os.environ.get("CKPT_DIR") or f"checkpoints/{run_name}"
    print(f"Rank {rank}: Checkpoint directory set to {checkpoint_dir}")
    
    save_top_k = int(os.environ.get("SAVE_TOP_K", "-1"))
    callbacks: list[pl.Callback] = [
        ModelCheckpoint(
            monitor="val_mse",
            mode="min",
            dirpath=checkpoint_dir,
            save_top_k=save_top_k,
            save_last=True,  # creates last.ckpt symlink for easy auto-resume across jobs
            filename="{epoch}-{val_mse:.4e}",
        ),
    ]
    
    # Log checkpoint path
    if rank == 0:
        print(f"Checkpoints will be saved to: {checkpoint_dir}")
        if logger:
            logger.experiment.config.update({"checkpoint_dir": checkpoint_dir})

    print(f"Rank {rank}: Setting up DDP strategy...")
    strategy = _RankAwareDDPStrategy(
        find_unused_parameters=False,
        # Don't let Lightning initialize distributed since we already did
        process_group_backend=None,
        mpi_rank=rank,
    )

    print(f"Rank {rank}: Creating PyTorch Lightning trainer...")
    
    # Use explicit values for devices and nodes (similar to test file)
    devices = 1  # One GPU per process
    num_nodes = size  # Total number of nodes
    
    trainer = pl.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=cfg.trainer.accelerator,
        devices=devices,
        num_nodes=num_nodes,
        precision=cfg.trainer.precision,  # type: ignore
        callbacks=callbacks,
        logger=logger,
        strategy=strategy,
        deterministic=os.environ.get("DETERMINISTIC", "1") == "1",
        log_every_n_steps=10,
    )
    print(f"Rank {rank}: Trainer created successfully")

    print(f"Rank {rank}: Creating data module...")
    data_module = LMDBDataModule(cfg.dataset, cfg.val_dataset)
    print(f"Rank {rank}: Creating model...")
    model: nn.Module = hydra.utils.instantiate(cfg.model)

    if rank == 0:
        _log_effective_disco_config(model)

    n_ckpt = _maybe_apply_gradient_checkpointing(model)
    if n_ckpt and rank == 0:
        print(f"Rank {rank}: GRADIENT_CHECKPOINTING=1 — wrapped {n_ckpt} module(s)")

    # Log number of parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Rank {rank}: Model parameters - Total: {total_params:,}, Trainable: {trainable_params:,}")
    
    # Log parameters to wandb
    if rank == 0 and logger:
        logger.experiment.config.update({
            "model_total_parameters": total_params,
            "model_trainable_parameters": trainable_params
        })
    
    print(f"Rank {rank}: Creating lightning module...")
    lightning_module: pl.LightningModule = SlabReconstructionModule(
        model=model, optimizer_cfg=cfg.optimizer, scheduler_cfg=cfg.scheduler
    )
    print(f"Rank {rank}: Starting training...")

    ckpt_path = os.environ.get("RESUME_CKPT", None)
    trainer.fit(model=lightning_module, datamodule=data_module, ckpt_path=ckpt_path)
    
    # Clean up distributed process group
    if 'OMPI_COMM_WORLD_RANK' in os.environ:
        dist.destroy_process_group()
        print(f"Rank {rank}: Distributed process group destroyed")


if __name__ == "__main__":
    train()
