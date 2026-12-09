import pytorch_lightning as pl
from configs.base import OptimizerConfig, SchedulerConfig
import torch
import torch.nn.functional as F
import meddlr.metrics.functional as metrics
import hydra
import matplotlib.pyplot as plt
import numpy as np
import wandb



def _l2(pred, target):
    return torch.nn.functional.mse_loss(torch.view_as_real(pred), torch.view_as_real(target))


def _compute_loss(pred, target):
    """L2 loss: MSE on the real and imaginary channels of the complex image."""
    return _l2(pred, target)


class SlabReconstructionModule(pl.LightningModule):
    """
    PyTorch Lightning module for slab MRI reconstruction.

    This module wraps a reconstruction model and handles training and validation steps,
    including loss computation (MSE), logging, and evaluation metrics (PSNR, SSIM).
    It supports configurable optimizer and learning rate scheduler via Hydra configs.

    Args:
        model: The neural network model for reconstruction.
        optimizer_cfg: Hydra config for optimizer (e.g., Adam, AdamW, SGD).
        scheduler_cfg: Hydra config for learning rate scheduler (e.g., ReduceLROnPlateau, CosineAnnealingLR).

    Methods:
        forward(kspace, maps): Runs the model forward pass.
        training_step(batch, batch_idx): Computes training loss and logs it.
        validation_step(batch, batch_idx): Computes validation loss, PSNR, SSIM, and logs them.
        configure_optimizers(): Sets up optimizer and scheduler using Hydra instantiation.
    """
    def __init__(self, model: torch.nn.Module, optimizer_cfg: OptimizerConfig, scheduler_cfg: SchedulerConfig):
        super().__init__()
        self.model = model
        self.optimizer_cfg = optimizer_cfg
        self.scheduler_cfg = scheduler_cfg
        self.save_hyperparameters(ignore=["model"])
        
    def forward(self, kspace, maps, mask):
        return self.model(kspace, maps, mask)
    
    def training_step(self, batch, batch_idx):
        kspace, maps, target, mask = batch.kspace, batch.maps, batch.target, batch.mask
        pred = self(kspace, maps, mask)
        # Use view_as_real to handle complex tensors
        loss = _compute_loss(pred, target)
        
        # Calculate metrics using meddlr
        # Convert to magnitude for metrics (if complex)
        if pred.is_complex():
            pred_mag = torch.abs(pred)
            target_mag = torch.abs(target)
        else:
            pred_mag = pred
            target_mag = target
        
        # Calculate PSNR for training
        train_psnr = metrics.psnr(pred_mag, target_mag)
        
        self.log("train_mse", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_psnr", train_psnr, prog_bar=True, on_step=True, on_epoch=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        kspace, maps, target, mask = batch.kspace, batch.maps, batch.target, batch.mask
        pred = self(kspace, maps, mask)
        # Use view_as_real to handle complex tensors
        loss = _compute_loss(pred, target)
        
        # Calculate metrics using meddlr
        # Convert to magnitude for metrics (if complex)
        if pred.is_complex():
            pred_mag = torch.abs(pred)
            target_mag = torch.abs(target)
        else:
            pred_mag = pred
            target_mag = target
        
        # Calculate PSNR and SSIM.  SSIM uses the Wang convention (data_range =
        # reference maximum).
        psnr = metrics.psnr(pred_mag, target_mag)
        ssim = metrics.ssim(pred_mag, target_mag, method="wang")
        
        self.log("val_mse", loss, prog_bar=True, on_epoch=True, sync_dist=True)
        self.log("val_psnr", psnr, prog_bar=True, on_epoch=True, sync_dist=True)
        self.log("val_ssim", ssim, prog_bar=True, on_epoch=True, sync_dist=True)
        
        # Log sample images every 5 epochs
        if self.current_epoch % 5 == 0:
            self._log_sample_images(pred_mag, target_mag, batch_idx)
        
        return loss
    
    def _log_sample_images(self, pred_mag: torch.Tensor, target_mag: torch.Tensor, batch_idx: int):
        """
        Log sample reconstruction images for visualization.
        Selects 5 validation indices and plots reconstruction vs target.
        """
        # Only log for the first batch to avoid too many images
        if batch_idx != 0:
            return
            
        # Select 5 sample indices (or less if batch is smaller)
        batch_size = pred_mag.shape[0]
        num_samples = min(5, batch_size)
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, num_samples, figsize=(3*num_samples, 6))
        if num_samples == 1:
            axes = axes.reshape(2, 1)
        
        # Select middle slice for 3D visualization
        slice_idx = pred_mag.shape[2] // 2  # Middle slice in D dimension
        
        for i in range(num_samples):
            # Get prediction and target for this sample
            pred_sample = pred_mag[i, 0, slice_idx, :, :].cpu().numpy()  # Remove batch and channel dims
            target_sample = target_mag[i, 0, slice_idx, :, :].cpu().numpy()
            
            # Normalize for visualization
            pred_norm = (pred_sample - pred_sample.min()) / (pred_sample.max() - pred_sample.min() + 1e-8)
            target_norm = (target_sample - target_sample.min()) / (target_sample.max() - target_sample.min() + 1e-8)
            
            # Plot prediction (top row)
            axes[0, i].imshow(pred_norm, cmap='gray', aspect='equal')
            axes[0, i].set_title(f'Pred {i+1}')
            axes[0, i].axis('off')
            
            # Plot target (bottom row)
            axes[1, i].imshow(target_norm, cmap='gray', aspect='equal')
            axes[1, i].set_title(f'Target {i+1}')
            axes[1, i].axis('off')
        
        # Add overall title
        fig.suptitle(f'Reconstruction vs Target (Epoch {self.current_epoch}, Slice {slice_idx})', fontsize=14)
        plt.tight_layout()
        
        # Save the figure to a temporary file and log it
        try:
            import tempfile
            import os
            
            # Create temp file
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp_file:
                fig.savefig(tmp_file.name, dpi=150, bbox_inches='tight')
                tmp_file_path = tmp_file.name
            
            # Debug: Print logger type and class
            print(f"Logger type: {type(self.logger)}")
            if self.logger is not None:
                print(f"Logger class: {self.logger.__class__.__name__}")
                if hasattr(self.logger, 'experiment'):
                    print(f"Experiment type: {type(self.logger.experiment)}")
                    print(f"Experiment class: {self.logger.experiment.__class__.__name__}")
            
            # Log the image file - handle different logger types
            if hasattr(self.logger, 'experiment'):
                # Check if it's a WandB Run object
                if hasattr(self.logger.experiment, 'log'):
                    # WandB logger
                    self.logger.experiment.log({
                        'validation_samples': wandb.Image(tmp_file_path)
                    })
                elif hasattr(self.logger.experiment, 'add_figure'):
                    # TensorBoard logger
                    self.logger.experiment.add_figure(
                        'validation_samples', 
                        fig, 
                        global_step=self.global_step
                    )
                else:
                    print(f"Unknown experiment type: {type(self.logger.experiment)}")
            elif hasattr(self.logger, 'log'):
                # Direct WandB logger
                self.logger.log({
                    'validation_samples': wandb.Image(tmp_file_path)
                })
            else:
                print(f"Unknown logger type: {type(self.logger)}")
                
            # Clean up temp file
            os.unlink(tmp_file_path)
            
        except Exception as e:
            print(f"Failed to log images: {e}")
            import traceback
            traceback.print_exc()
        
        # Close the figure to free memory
        plt.close(fig)
    
    def configure_optimizers(self):
        # Instantiate optimizer with model parameters
        optimizer = hydra.utils.instantiate(self.optimizer_cfg, params=self.parameters())
        
        # Instantiate scheduler with optimizer
        scheduler = hydra.utils.instantiate(self.scheduler_cfg, optimizer=optimizer)
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_mse"
            }
        } 