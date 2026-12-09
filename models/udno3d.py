"""
U-shaped DISCO Neural Operator
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F

from neuralop.layers.discrete_continuous_convolution import EquidistantDiscreteContinuousConv3d as DISCO3d


def _disco3d(**kwargs) -> DISCO3d:
    """Build a DISCO layer, refusing one whose basis does not intersect the grid.

    radius_cutoff is a proportion of the grid, so a value tuned for a fine grid can
    discretise to an all-zero filter matrix on a coarser one. Such a layer returns zero
    for any input and receives zero gradient, and it leaves no trace in the state dict --
    it trains and loads without error and scores whatever the surrounding network does.
    """
    conv = DISCO3d(**kwargs)
    if conv.local_filter_matrix.abs().max() == 0:
        raise ValueError(
            f"DISCO filter matrix is identically zero at in_shape={kwargs['in_shape']} "
            f"radius_cutoff={kwargs['radius_cutoff']}: the basis does not intersect the "
            f"grid, so this layer cannot learn. Raise radius_cutoff."
        )
    return conv

class UDNO3D(nn.Module):
    """
    U-shaped DISCO Neural Operator in PyTorch for 3D data
    """

    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        radius_cutoff: float,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.0,
        in_shape: Tuple[int, int, int] = (64, 64, 64),
        kernel_shape: Tuple[int, int, int] = (3, 3, 3),
        basis_type: str = "piecewise_linear3d",
    ):
        """
        Parameters
        ----------
        in_chans : int
            Number of channels in the input to the U-Net model.
        out_chans : int
            Number of channels in the output to the U-Net model.
        radius_cutoff : float
            Control the effective radius of the DISCO kernel. Values are
            between 0.0 and 1.0. The radius_cutoff is represented as a proportion
            of the normalized input space, to ensure that kernels are resolution
            invaraint.
        chans : int, optional
            Number of output channels of the first DISCO layer. Default is 32.
        num_pool_layers : int, optional
            Number of down-sampling and up-sampling layers. Default is 4.
        drop_prob : float, optional
            Dropout probability. Default is 0.0.
        in_shape : Tuple[int, int, int]
            Shape of the input to the UDNO3D. This is required to dynamically
            compile DISCO kernels for resolution invariance.
        kernel_shape : Tuple[int, int, int], optional
            Shape of the DISCO kernel. Default is (3, 3, 3). This corresponds to 3
            rings in each dimension for isotropic kernels.

            Note: This is NOT kernel_size, as under the DISCO framework,
            kernels are dynamically compiled to support resolution invariance.
        """
        super().__init__()
        assert len(in_shape) == 3, "Input shape must be 3D"

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob
        self.in_shape = in_shape
        self.kernel_shape = kernel_shape


        self.down_sample_layers = nn.ModuleList(
            [
                DISCOBlock(
                    in_chans,
                    chans,
                    radius_cutoff,
                    drop_prob,
                    in_shape,
                    kernel_shape,
                    basis_type=basis_type,
                )
            ]
        )
        ch = chans
        shape = (in_shape[0] // 2, in_shape[1] // 2, in_shape[2] // 2)
        radius_cutoff = radius_cutoff * 2
        for _ in range(num_pool_layers - 1):
            self.down_sample_layers.append(
                DISCOBlock(
                    ch,
                    ch * 2,
                    radius_cutoff,
                    drop_prob,
                    in_shape=shape,
                    kernel_shape=kernel_shape,
                    basis_type=basis_type,
                )
            )
            ch *= 2
            shape = (shape[0] // 2, shape[1] // 2, shape[2] // 2)
            radius_cutoff *= 2

        self.bottleneck = DISCOBlock(
            ch,
            ch * 2,
            radius_cutoff,
            drop_prob,
            in_shape=shape,
            kernel_shape=kernel_shape,
            basis_type=basis_type,
        )

        self.up = nn.ModuleList()
        self.up_transpose = nn.ModuleList()
        for _ in range(num_pool_layers - 1):
            self.up_transpose.append(
                TransposeDISCOBlock(
                    ch * 2,
                    ch,
                    radius_cutoff,
                    in_shape=shape,
                    kernel_shape=kernel_shape,
                    basis_type=basis_type,
                )
            )
            shape = (shape[0] * 2, shape[1] * 2, shape[2] * 2)
            radius_cutoff /= 2
            self.up.append(
                DISCOBlock(
                    ch * 2,
                    ch,
                    radius_cutoff,
                    drop_prob,
                    in_shape=shape,
                    kernel_shape=kernel_shape,
                    basis_type=basis_type,
                )
            )
            ch //= 2

        self.up_transpose.append(
            TransposeDISCOBlock(
                ch * 2,
                ch,
                radius_cutoff,
                in_shape=shape,
                kernel_shape=kernel_shape,
                basis_type=basis_type,
            )
        )
        shape = (shape[0] * 2, shape[1] * 2, shape[2] * 2)
        radius_cutoff /= 2
        self.up.append(
            nn.Sequential(
                DISCOBlock(
                    ch * 2,
                    ch,
                    radius_cutoff,
                    drop_prob,
                    in_shape=shape,
                    kernel_shape=kernel_shape,
                    basis_type=basis_type,
                ),
                nn.Conv3d(
                    ch, self.out_chans, kernel_size=1, stride=1
                ),  # 1x1x1 conv is always res-invariant (voxel wise channel transformation)
            )
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        image : torch.Tensor
            Input 5D tensor of shape `(N, in_chans, D, H, W)`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape `(N, out_chans, D, H, W)`.
        """
        stack = []
        output = image

        # apply down-sampling layers
        for layer in self.down_sample_layers:
            output = layer(output)
            stack.append(output)
            output = F.avg_pool3d(output, kernel_size=2, stride=2, padding=0)

        output = self.bottleneck(output)

        # apply up-sampling layers
        for transpose, disco in zip(self.up_transpose, self.up):
            downsample_layer = stack.pop()
            output = transpose(output)

            # Handle potential size mismatch using interpolation
            if output.shape[2:] != downsample_layer.shape[2:]:
                output = F.interpolate(
                    output, size=downsample_layer.shape[2:], mode="trilinear", align_corners=False
                )

            output = torch.cat([output, downsample_layer], dim=1)
            output = disco(output)

        return output


class DISCOBlock(nn.Module):
    """
    A DISCO Block that consists of two DISCO layers each followed by
    instance normalization, LeakyReLU activation and dropout.
    """

    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        radius_cutoff: float,
        drop_prob: float,
        in_shape: Tuple[int, int, int],
        kernel_shape: Tuple[int, int, int] = (3, 3, 3),
        basis_type: str = "piecewise_linear3d",
    ):
        """
        Parameters
        ----------
        in_chans : int
            Number of channels in the input.
        out_chans : int
            Number of channels in the output.
        radius_cutoff : float
            Control the effective radius of the DISCO kernel. Values are
            between 0.0 and 1.0. The radius_cutoff is represented as a proportion
            of the normalized input space, to ensure that kernels are resolution
            invaraint.
        in_shape : Tuple[int, int, int]
            Unbatched spatial 3D shape of the input to this block.
            Required to dynamically compile DISCO kernels for resolution invariance.
        kernel_shape : Tuple[int, int, int], optional
            Shape of the DISCO kernel. Default is (3, 3, 3). This corresponds to 3
            rings in each dimension for isotropic kernels.

            Note: This is NOT kernel_size, as under the DISCO framework,
            kernels are dynamically compiled to support resolution invariance.
        drop_prob : float
            Dropout probability.
        """
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans
        self.drop_prob = drop_prob

        self.layers = nn.Sequential(
            _disco3d(
                in_channels=in_chans,
                out_channels=out_chans,
                in_shape=in_shape,
                out_shape=in_shape,
                kernel_shape=list(kernel_shape),
                bias=False,
                radius_cutoff=radius_cutoff,
                basis_type=basis_type,
            ),
            nn.InstanceNorm3d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout3d(drop_prob),
            _disco3d(
                in_channels=out_chans,
                out_channels=out_chans,
                in_shape=in_shape,
                out_shape=in_shape,
                kernel_shape=list(kernel_shape),
                bias=False,
                radius_cutoff=radius_cutoff,
                basis_type=basis_type,
            ),
            nn.InstanceNorm3d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Dropout3d(drop_prob),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        image : torch.Tensor
            Input 5D tensor of shape `(N, in_chans, D, H, W)`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape `(N, out_chans, D, H, W)`.
        """
        return self.layers(image)


class TransposeDISCOBlock(nn.Module):
    """
    A transpose DISCO Block that consists of an up-sampling layer followed by a
    DISCO layer, instance normalization, and LeakyReLU activation.
    """

    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        radius_cutoff: float,
        in_shape: Tuple[int, int, int],
        kernel_shape: Tuple[int, int, int] = (3, 3, 3),
        basis_type: str = "piecewise_linear3d",
    ):
        """
        Parameters
        ----------
        in_chans : int
            Number of channels in the input.
        out_chans : int
            Number of channels in the output.
        radius_cutoff : float
            Control the effective radius of the DISCO kernel. Values are
            between 0.0 and 1.0. The radius_cutoff is represented as a proportion
            of the normalized input space, to ensure that kernels are resolution
            invaraint.
        in_shape : Tuple[int, int, int]
            Unbatched spatial 3D shape of the input to this block.
            Required to dynamically compile DISCO kernels for resolution invariance.
        kernel_shape : Tuple[int, int, int], optional
            Shape of the DISCO kernel. Default is (3, 3, 3). This corresponds to 3
            rings in each dimension for isotropic kernels.

            Note: This is NOT kernel_size, as under the DISCO framework,
            kernels are dynamically compiled to support resolution invariance
        """
        super().__init__()

        self.in_chans = in_chans
        self.out_chans = out_chans

        self.layers = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True),
            _disco3d(
                in_channels=in_chans,
                out_channels=out_chans,
                in_shape=(2 * in_shape[0], 2 * in_shape[1], 2 * in_shape[2]),
                out_shape=(2 * in_shape[0], 2 * in_shape[1], 2 * in_shape[2]),
                kernel_shape=list(kernel_shape),
                bias=False,
                radius_cutoff=(radius_cutoff / 2),
                basis_type=basis_type,
            ),
            nn.InstanceNorm3d(out_chans),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        image : torch.Tensor
            Input 5D tensor of shape `(N, in_chans, D, H, W)`.

        Returns
        -------
        torch.Tensor
            Output tensor of shape `(N, out_chans, D*2, H*2, W*2)`.
        """
        return self.layers(image)


if __name__ == "__main__":
    # Test the UDNO3D model with random input
    import torch
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Model parameters
    in_chans = 1
    out_chans = 1
    radius_cutoff = 0.05
    chans = 32
    num_pool_layers = 2  # Reduced for faster testing
    in_shape = (256, 256, 160)
    kernel_shape = (3, 3, 3)
    
    # Create model
    print("Creating UDNO3D model...")
    model = UDNO3D(
        in_chans=in_chans,
        out_chans=out_chans,
        radius_cutoff=radius_cutoff,
        chans=chans,
        num_pool_layers=num_pool_layers,
        in_shape=in_shape,
        kernel_shape=kernel_shape,
    ).to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create random input
    batch_size = 1
    input_tensor = torch.randn(batch_size, in_chans, *in_shape).to(device)
    print(f"Input shape: {input_tensor.shape}")
    
    # Forward pass with GPU memory monitoring
    print("Running forward pass...")
    model.eval()
    
    if device.type == "cuda":
        # Clear cache and reset peak memory stats
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        
        # Record memory before forward pass
        memory_before = torch.cuda.memory_allocated(device) / 1024**3  # GB
        print(f"GPU memory before forward pass: {memory_before:.2f} GB")
    
    with torch.no_grad():
        output = model(input_tensor)
    
    if device.type == "cuda":
        # Record memory after forward pass
        memory_after = torch.cuda.memory_allocated(device) / 1024**3  # GB
        peak_memory = torch.cuda.max_memory_allocated(device) / 1024**3  # GB
        print(f"GPU memory after forward pass: {memory_after:.2f} GB")
        print(f"Peak GPU memory usage: {peak_memory:.2f} GB")
        print(f"Memory increase: {memory_after - memory_before:.2f} GB")
    
    print(f"Output shape: {output.shape}")
    print(f"Output min: {output.min().item():.4f}")
    print(f"Output max: {output.max().item():.4f}")
    print(f"Output mean: {output.mean().item():.4f}")
    print(f"Output std: {output.std().item():.4f}")
    
    print("Forward pass completed successfully!")
