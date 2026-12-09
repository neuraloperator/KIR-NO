from pathlib import Path
from typing import (
    Literal,
    Sequence,
    Optional,
    cast,
)

import meddlr.ops as oF
import h5py
import torch
from torch.utils.data import Dataset
import logging
import os
from data.subsample import MaskFunc
import numpy as np
import lmdb

logger = logging.getLogger(__name__)


from data.sample_types import VolumeSample, DownsampledVolumeSample


class SenseModel(torch.nn.Module):
    def __init__(self, maps: torch.Tensor): 
        super().__init__()
        assert maps.dim() == 5, (
            f"maps must have 5 dimensions (B, C, X, Y, Z), got {maps.dim()}"
        )
        self.maps = maps

    def forward(self, i: torch.Tensor) -> torch.Tensor:
        """Convert image to k-space using sensitivity maps and FFT.

        Args:
            i: Input image tensor

        Returns:
            k-space data
        """
        assert i.dim() == 5, (
            f"image must have 5 dimensions (B, C, X, Y, Z), got {i.dim()}"
        )
        i_map = i * self.maps
        k = oF.fftnc(i_map, (-3, -2, -1))
        return k

    def backward(self, kspace: torch.Tensor) -> torch.Tensor:
        """Convert k-space to image using sensitivity maps and inverse FFT.

        Args:
            kspace: Input k-space data

        Returns:
            Image data
        """
        assert kspace.dim() == 5, (
            f"kspace must have 5 dimensions (B, C, X, Y, Z), got {kspace.dim()}"
        )
        i = oF.ifftnc(kspace, (-3, -2, -1)) * self.maps.conj()
        i_red = i.sum(1, keepdim=True)
        return i_red

KSPACE_BASE_DIMS = (512, 512, 160)

def downsample_tensor(
    tensor: torch.Tensor, scale: float | Sequence[float], axes: Sequence[int] | None = None
) -> torch.Tensor:
    """Downsample tensor using trilinear interpolation if scale < 1.0.

    Args:
        tensor: Input tensor to downsample
        scale: Downsampling factor (0 < scale <= 1)
        axes: Axes to downsample (default: [0, 1, 2] for X, Y, Z dimensions)
    """
    # Normalize scale to per-axis list for logic below
    if isinstance(scale, (list, tuple)):
        scale_list = list(scale)
    else:
        # broadcast scalar to 3 axes
        scale_value = cast(float, scale)
        scale_list = [float(scale_value)] * 3

    if all(s == 1.0 for s in scale_list):
        return tensor

    if axes is None:
        axes = [0, 1, 2]

    original_shape = list(tensor.shape)
    new_shape = original_shape.copy()

    # Map requested axes to per-axis scales. If axes is None, assume first 3 spatial dims [0,1,2]
    if axes is None:
        axes = [0, 1, 2]

    for i, axis in enumerate(axes):
        if axis < len(original_shape):
            # Choose corresponding scale factor; if fewer scales provided, use last provided for remaining
            scale_factor = scale_list[i] if i < len(scale_list) else scale_list[-1]
            new_shape[axis] = int(original_shape[axis] * scale_factor)

    original_dim = tensor.dim()

    # Handle complex tensors by interpolating real and imaginary parts separately
    if tensor.is_complex():
        real_part = downsample_tensor_real(tensor.real, new_shape, original_dim)
        imag_part = downsample_tensor_real(tensor.imag, new_shape, original_dim)
        return torch.complex(real_part, imag_part)
    else:
        return downsample_tensor_real(tensor, new_shape, original_dim)


def downsample_tensor_real(
    tensor: torch.Tensor, new_shape: list, original_dim: int
) -> torch.Tensor:
    """Helper method to downsample real tensors."""
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.dim() == 4:
        tensor = tensor.permute(3, 0, 1, 2).unsqueeze(0)
    # else:
    #     raise ValueError(f"Unsupported tensor dimension: {tensor.dim()}")

    spatial_dims = new_shape[:3]
    output_size = tuple(spatial_dims)

    downsampled = torch.nn.functional.interpolate(
        tensor, size=output_size, mode="trilinear", align_corners=False
    )

    if original_dim == 3:
        downsampled = downsampled.squeeze(0).squeeze(0)
    elif original_dim == 4:
        downsampled = downsampled.squeeze(0).permute(1, 2, 3, 0)

    return downsampled


def downsample_kspace(
    kspace: torch.Tensor,
    maps: torch.Tensor,
    maps_ds: torch.Tensor,
    scale: float | Sequence[float],
    axes: list[int] = [0, 1, 2],
) -> torch.Tensor:
    """Downsample k-space data using SenseModel.

    Process: k-space -> image space -> downsample -> k-space

    Args:
        kspace: k-space data (X, Y, Z, C)
        maps: sensitivity maps (X, Y, Z, C)
        maps_ds: downsampled sensitivity maps (X, Y, Z, C)
        scale: Downsampling factor (0 < scale <= 1)
        axes: List of axes to downsample. Defaults to [0, 1, 2] (all spatial axes)
    """
    # Normalize scale to list for early-exit check
    if isinstance(scale, (list, tuple)):
        scale_list = list(scale)
    else:
        scale_value = cast(float, scale)
        scale_list = [float(scale_value)] * 3
    if all(s == 1.0 for s in scale_list):
        return kspace

    if kspace.dim() == 4:
        kspace = kspace.unsqueeze(0)

    # bxyzc->bcxyz
    kspace = kspace.permute(0, 4, 1, 2, 3)

    # Create SenseModel for k-space to image space conversion
    A = SenseModel(maps)

    # Convert k-space to image space (adjoint=True for inverse Fourier)
    image = A.backward(kspace)
    # bcxyz->bxyzc
    image = image.permute(0, 2, 3, 4, 1).squeeze(0)

    # Downsample image using the existing downsample_tensor method
    downsampled_image = downsample_tensor(image, scale, axes=axes)

    # Add batch dimension back for SenseModel
    # xyzc->cxyz
    downsampled_image = downsampled_image.permute(3, 0, 1, 2).unsqueeze(0)

    # Convert back to k-space (adjoint=False for forward Fourier)
    A = SenseModel(maps_ds)
    downsampled_kspace = A.forward(downsampled_image).squeeze(0)
    return downsampled_kspace

def center_crop_tensor(
    tensor: torch.Tensor, new_sizes: Sequence[int], axes: Sequence[int] | None = None
) -> torch.Tensor:
    """Center-crop a tensor along given spatial axes to new sizes.

    Supports 3D tensors (X,Y,Z) and 4D tensors (X,Y,Z,C) with channel last.
    Complex tensors are handled by cropping real and imaginary parts consistently.
    """
    if axes is None:
        axes = [0, 1, 2]

    original_shape = list(tensor.shape)
    assert len(new_sizes) == len(axes)

    def _crop_real(t: torch.Tensor) -> torch.Tensor:
        slices = [slice(None)] * t.dim()
        for i, axis in enumerate(axes):
            size = int(new_sizes[i])
            curr = t.shape[axis]
            if size >= curr:
                continue
            start = (curr - size) // 2
            end = start + size
            slices[axis] = slice(start, end)
        return t[tuple(slices)]

    if tensor.is_complex():
        real_cropped = _crop_real(tensor.real)
        imag_cropped = _crop_real(tensor.imag)
        return torch.complex(real_cropped, imag_cropped)
    else:
        return _crop_real(tensor)

def downsample_kspace_direct(
    kspace: torch.Tensor, scale: float | Sequence[float]
) -> torch.Tensor:
    """Downsample k-space directly by striding along spatial axes.

    Args:
        kspace: Tensor with shape (X, Y, Z, C)
        scale: float or [sx, sy, sz] with values in (0,1], where 0.5 keeps every 2nd sample
    """
    if isinstance(scale, (list, tuple)):
        scales = list(scale)
    else:
        s = cast(float, scale)
        scales = [float(s)] * 3

    if all(s == 1.0 for s in scales):
        return kspace

    # Convert scale to integer strides (e.g., 0.5 -> 2)
    strides = [max(1, int(round(1.0 / s))) for s in scales]
    x_stride, y_stride, z_stride = strides
    return kspace[::x_stride, ::y_stride, ::z_stride, :]

class LMDBVolumeDataset(Dataset):
    """
    Reads a pre-masked SKM-TEA/BraTS LMDB.
    """

    def __init__(self, root_dir: Path, norm_constant: float = 3e7, **kwargs):
        super().__init__()
        root_dir = Path(root_dir)
        self.root_dir = root_dir
        self.norm_constant = norm_constant

        self.env_kspace = lmdb.open(str(root_dir / "kspace"), readonly=True, lock=False)
        self.env_maps = lmdb.open(str(root_dir / "maps"), readonly=True, lock=False)
        self.env_masks = lmdb.open(str(root_dir / "masks"), readonly=True, lock=False)
        self.env_target = lmdb.open(str(root_dir / "target"), readonly=True, lock=False)
        self.env_shapes = lmdb.open(str(root_dir / "shapes"), readonly=True, lock=False)

        # Build key mapping (handles non-contiguous keys like missing 40, 77)
        with self.env_shapes.begin() as txn:
            self.keys = sorted([k.decode() for k, _ in txn.cursor()], key=lambda x: int(x))
            coils = os.environ.get("COILS")
            if coils:
                import json
                kept = [k for k in self.keys
                        if json.loads(txn.get(k.encode()).decode())["kspace"][0] == int(coils)]
                if len(kept) != len(self.keys):
                    print(f"[LMDBVolumeDataset] COILS={coils}: kept {len(kept)} of "
                          f"{len(self.keys)} volumes  root={root_dir}", flush=True)
                self.keys = kept
            self.length = len(self.keys)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        key = self.keys[i].encode()

        with self.env_kspace.begin() as txn:
            kspace_bytes = txn.get(key)
        with self.env_maps.begin() as txn:
            maps_bytes = txn.get(key)
        with self.env_masks.begin() as txn:
            mask_bytes = txn.get(key)
        with self.env_target.begin() as txn:
            target_bytes = txn.get(key)
        with self.env_shapes.begin() as txn:
            shapes_json = txn.get(key)
            if shapes_json is None:
                raise KeyError(f"Shape info for sample {i} not found in LMDB.")
            import json
            shapes_info = json.loads(shapes_json.decode('utf-8'))

        kspace = np.frombuffer(kspace_bytes, dtype=np.complex64).reshape(tuple(shapes_info["kspace"])) / self.norm_constant
        maps = np.frombuffer(maps_bytes, dtype=np.complex64).reshape(tuple(shapes_info["maps"]))
        mask = np.frombuffer(mask_bytes, dtype=np.complex64).reshape(tuple(shapes_info["mask"]))
        target = np.frombuffer(target_bytes, dtype=np.complex64).reshape(tuple(shapes_info["target"])) / self.norm_constant

        return DownsampledVolumeSample(torch.from_numpy(kspace.copy()), torch.from_numpy(maps.copy()), torch.from_numpy(target.copy()), torch.from_numpy(mask.copy()))


class VolumeDataset(Dataset):
    def __init__(
        self,
        fpaths: Sequence[str | Path],
        echo: Literal[1, 2] = 1,
        slug: str = "skmtea-vol",
        dtype: torch.dtype = torch.complex64,
        scale: float | Sequence[float] = (1.0, 1.0, 1.0),
        mask_func: Optional[MaskFunc] = None,
        mask_seed: Optional[int] = None,
    ):
        self.fpaths = fpaths
        self.echo = echo - 1
        self.slug = slug
        self.dtype = dtype
        # Normalize scale to 3-element list
        if isinstance(scale, (list, tuple)):
            self.scale = list(scale)
        else:
            s = cast(float, scale)
            self.scale = [float(s)] * 3
        self.mask: torch.Tensor | None = None
        self.mask_center: float | None = None
        self.mask_func = mask_func
        self.mask_seed = mask_seed

        # Validate parameters
        if echo not in [1, 2]:
            raise ValueError(f"echo must be 1 or 2, got {echo}")
        if len(self.scale) != 3:
            raise ValueError(f"scale must have 3 elements [sx, sy, sz], got {self.scale}")
        for s in self.scale:
            if s <= 0 or s > 1:
                raise ValueError(f"each scale must be between 0 and 1, got {self.scale}")

    def __len__(self):
        return len(self.fpaths)

    def __getitem__(self, idx: int) -> VolumeSample | DownsampledVolumeSample:
        fp = self.fpaths[idx]

        if not Path(fp).exists():
            raise FileNotFoundError(f"File not found: {fp}")

        try:
            with h5py.File(fp, "r") as f:
                # Load kspace: (X, Y, Z, C) = (512, 512, 160, 8)
                kspace = torch.from_numpy(f["kspace"][:, :, :, self.echo, :]).to(  # type: ignore
                    dtype=self.dtype
                )
                kspace = oF.fftnc(
                    kspace, (0)
                )  # IFFT over X (already 1D FFT'd as described in SKM-TEA paper)

                # Load maps: (X, Y, Z, C)
                maps = torch.from_numpy(f["maps"][:, :, :, :, 0]).to(dtype=self.dtype)  # type: ignore

                # Load target: (X, Y, Z)
                target = torch.from_numpy(f["target"][:, :, :, self.echo, 0]).to(  # type: ignore
                    dtype=self.dtype
                )

                # Apply downsampling if any axis scale < 1.0
                if any(s < 1.0 for s in self.scale):
                    maps_old = maps.clone()
                    # Downsample maps and target normally
                    maps = downsample_tensor(maps, self.scale)
                    target = downsample_tensor(target, self.scale)

                    # Downsample kspace using SenseModel (k-space -> image -> downsample -> k-space)
                    kspace = downsample_kspace(
                        kspace,
                        # xyzc->cxyz
                        maps_old.permute(3, 0, 1, 2).unsqueeze(0),
                        # xyzc->cxyz
                        maps.permute(3, 0, 1, 2).unsqueeze(0),
                        self.scale,
                    )
                    # reshaping
                    # xyzc->cxyz
                    maps = maps.permute(3, 0, 1, 2)
                    target = target.unsqueeze(0)
                else:
                    # xyzc->cxyz
                    maps = maps.permute(3, 0, 1, 2)
                    target = target.unsqueeze(0)
                    # xyzc->cxyz
                    kspace = kspace.permute(3, 0, 1, 2)

                # generate mask if not already generated
                if (self.mask_func and self.mask is None):
                    self.mask, self.mask_center = self.mask_func(
                        kspace.shape, None, self.mask_seed
                    )
                    self.mask = torch.view_as_complex(self.mask)

                # apply mask to kspace (if specified)
                if self.mask is not None:
                    kspace = self.mask * kspace
                    return DownsampledVolumeSample(kspace, maps, target, self.mask)
                else:
                    return VolumeSample(kspace, maps, target)

        except Exception as e:
            logger.error(f"Error loading file {fp}: {e}")
            raise


class FOVVolumeDataset(Dataset):
    def __init__(
        self,
        fpaths: Sequence[str | Path],
        echo: Literal[1, 2] = 1,
        slug: str = "skmtea-fov-vol",
        dtype: torch.dtype = torch.complex64,
        scale: float | Sequence[float] = (1.0, 1.0, 1.0),
        mask_func: Optional[MaskFunc] = None,
        mask_seed: Optional[int] = None,
    ):
        self.fpaths = fpaths
        self.echo = echo - 1
        self.slug = slug
        self.dtype = dtype
        if isinstance(scale, (list, tuple)):
            self.scale = list(scale)
        else:
            s = cast(float, scale)
            self.scale = [float(s)] * 3
        self.mask: torch.Tensor | None = None
        self.mask_center: float | None = None
        self.mask_func = mask_func
        self.mask_seed = mask_seed

        if echo not in [1, 2]:
            raise ValueError(f"echo must be 1 or 2, got {echo}")
        if len(self.scale) != 3:
            raise ValueError(f"scale must have 3 elements [sx, sy, sz], got {self.scale}")
        for s in self.scale:
            if s <= 0 or s > 1:
                raise ValueError(f"each scale must be between 0 and 1, got {self.scale}")

    def __len__(self):
        return len(self.fpaths)

    def __getitem__(self, idx: int) -> VolumeSample | DownsampledVolumeSample:
        fp = self.fpaths[idx]

        if not Path(fp).exists():
            raise FileNotFoundError(f"File not found: {fp}")

        try:
            with h5py.File(fp, "r") as f:
                # Load kspace: (X, Y, Z, C)
                kspace = torch.from_numpy(f["kspace"][:, :, :, self.echo, :]).to(  # type: ignore
                    dtype=self.dtype
                )
                kspace = oF.fftnc(kspace, (0))  # IFFT over X (paper convention)

                # Load maps and target
                maps = torch.from_numpy(f["maps"][:, :, :, :, 0]).to(dtype=self.dtype)  # type: ignore
                target = torch.from_numpy(f["target"][:, :, :, self.echo, 0]).to(  # type: ignore
                    dtype=self.dtype
                )

                # If any axis requires FOV reduction
                if any(s < 1.0 for s in self.scale):
                    # Downsample k-space directly by striding
                    kspace = downsample_kspace_direct(kspace, self.scale)

                    # Compute new spatial sizes for center crop of maps/target
                    x, y, z, _ = maps.shape
                    new_sizes = [
                        int(round(x * self.scale[0])),
                        int(round(y * self.scale[1])),
                        int(round(z * self.scale[2])),
                    ]

                    # Center crop maps (X,Y,Z,C) and target (X,Y,Z)
                    maps = center_crop_tensor(maps, new_sizes, axes=[0, 1, 2])
                    target = center_crop_tensor(target, new_sizes, axes=[0, 1, 2])

                    # xyzc->cxyz and add batch dims consistent with other datasets
                    maps = maps.permute(3, 0, 1, 2)
                    target = target.unsqueeze(0)
                    kspace = kspace.permute(3, 0, 1, 2)
                else:
                    # xyzc->cxyz standard formatting
                    maps = maps.permute(3, 0, 1, 2)
                    target = target.unsqueeze(0)
                    kspace = kspace.permute(3, 0, 1, 2)

                # generate mask if not already generated
                if self.mask_func and self.mask is None:
                    self.mask, self.mask_center = self.mask_func(
                        kspace.shape, None, self.mask_seed
                    )
                    self.mask = torch.view_as_complex(self.mask)

                # apply mask to kspace (if specified)
                if self.mask is not None:
                    kspace = self.mask * kspace
                    return DownsampledVolumeSample(kspace, maps, target, self.mask)
                else:
                    return VolumeSample(kspace, maps, target)

        except Exception as e:
            logger.error(f"Error loading file {fp}: {e}")
            raise

class SlabDataset(Dataset):
    def __init__(
        self,
        fpaths: Sequence[str | Path],
        slab_size: int,
        slab_overlap: int = 0,
        echo: Literal[1, 2] = 1,
        slug: str = "skmtea-slab",
        dtype: str = "complex64",
        scale: float = 1.0,
        mask_func: Optional[MaskFunc] = None,
        mask_seed: Optional[int] = None,
        **kwargs,
    ):
        self.fpaths = fpaths
        self.slab_size = slab_size
        self.slab_overlap = slab_overlap
        self.echo = echo - 1
        self.slug = slug
        self.dtype = getattr(torch, dtype)
        self.scale = scale
        self.mask: torch.Tensor | None = None
        self.mask_center: float | None = None
        self.mask_func = mask_func
        self.mask_seed = mask_seed

        self.kspace_shape = tuple(int(x * scale) for x in KSPACE_BASE_DIMS)

        # Validate parameters
        if echo not in [1, 2]:
            raise ValueError(f"echo must be 1 or 2, got {echo}")
        if scale <= 0 or scale > 1:
            raise ValueError(f"scale must be between 0 and 1, got {scale}")
        if slab_size <= 0:
            raise ValueError(f"slab_size must be positive, got {slab_size}")
        if slab_size > 160:
            raise ValueError(f"slab_size must be <= 160 (Z dimension), got {slab_size}")
        if slab_overlap < 0:
            raise ValueError(f"slab_overlap must be >= 0, got {slab_overlap}")
        if slab_overlap >= slab_size:
            raise ValueError(
                f"slab_overlap must be < slab_size, got {slab_overlap} >= {slab_size}"
            )

        # Pre-compute slab indices for all volumes
        self.slab_indices = self._compute_all_slab_indices()
        self.total_slabs = sum(len(indices) for indices in self.slab_indices)

    def _compute_all_slab_indices(self) -> list[list[tuple[int, int]]]:
        """Pre-compute slab start/end indices for all volumes."""
        all_indices = []

        for fp in self.fpaths:
            if not Path(fp).exists():
                raise FileNotFoundError(f"File not found: {fp}")

            # Get Z dimension from file
            with h5py.File(fp, "r") as f:
                z_size = f["kspace"].shape[2]  # type: ignore # Z dimension

            # Compute slab indices for this volume
            volume_indices = self._compute_slab_indices(z_size)
            all_indices.append(volume_indices)

        return all_indices

    def _compute_slab_indices(self, z_size: int) -> list[tuple[int, int]]:
        """Compute start/end indices for all slabs in a volume."""
        indices = []
        stride = self.slab_size - self.slab_overlap

        z_start = 0
        while z_start < z_size:
            z_end = min(z_start + self.slab_size, z_size)
            indices.append((z_start, z_end))
            z_start += stride

            # Break if we can't fit another full slab
            if z_start + self.slab_size > z_size:
                # Add final slab if it has at least one slice
                if z_start < z_size:
                    indices.append((z_start, z_size))
                break

        return indices

    def _get_volume_and_slab_index(self, idx: int) -> tuple[int, int]:
        """Convert global slab index to (volume_idx, slab_idx)."""
        if idx < 0 or idx >= self.total_slabs:
            raise IndexError(f"Index {idx} out of range [0, {self.total_slabs})")

        volume_idx = 0
        slab_idx = idx

        for i, num_slabs in enumerate([len(indices) for indices in self.slab_indices]):
            if slab_idx < num_slabs:
                return i, slab_idx
            slab_idx -= num_slabs
            volume_idx += 1

        raise IndexError(f"Index {idx} exceeds total slabs")

    def __len__(self):
        return self.total_slabs

    def __getitem__(self, idx: int) -> VolumeSample | DownsampledVolumeSample:
        volume_idx, slab_idx = self._get_volume_and_slab_index(idx)
        fp = self.fpaths[volume_idx]
        z_start, z_end = self.slab_indices[volume_idx][slab_idx]

        if not Path(fp).exists():
            raise FileNotFoundError(f"File not found: {fp}")

        try:
            with h5py.File(fp, "r") as f:
                # Load full k-space volume for proper slab extraction
                kspace_full = torch.from_numpy(f["kspace"][:, :, :, self.echo, :]).to(  # type: ignore
                    dtype=self.dtype
                )
                kspace_full = oF.fftnc(kspace_full, (0))  # IFFT over X

                # Load full sensitivity maps for backward operation
                maps_full_np = f["maps"][:, :, :, :, 0]  # type: ignore[index]
                maps_full = torch.from_numpy(maps_full_np).to(
                    dtype=self.dtype
                )  

                # Load cropped sensitivity maps for forward operation
                maps_np = f["maps"][:, :, z_start:z_end, :, 0]  # type: ignore[index]
                maps = torch.from_numpy(maps_np).to(
                    dtype=self.dtype
                )  

                # Load target slab: (X, Y, K)
                target_np = f["target"][:, :, z_start:z_end, self.echo, 0]  # type: ignore[index]
                target = torch.from_numpy(target_np).to(dtype=self.dtype)

                # Extract k-space slab using proper physics:
                # k-space -> image space -> crop slab -> k-space
                kspace = self._extract_kspace_slab(
                    kspace_full, maps_full, maps, z_start, z_end
                )

                # Apply downsampling if scale < 1.0 (after slab extraction)
                if self.scale < 1.0:
                    maps_old = maps.clone()
                    # Downsample maps and target normally
                    maps = downsample_tensor(maps, self.scale, axes=[0, 1, 2])
                    target = downsample_tensor(target, self.scale, axes=[0, 1, 2])

                    # Downsample kspace using SenseModel (k-space -> image -> downsample -> k-space)
                    kspace = downsample_kspace(
                        kspace,
                        # xyzc->cxyz
                        maps_old.permute(3, 0, 1, 2).unsqueeze(0),
                        # xyzc->cxyz
                        maps.permute(3, 0, 1, 2).unsqueeze(0),
                        self.scale,
                    )
                    # reshaping
                    # xyzc->cxyz
                    maps = maps.permute(3, 0, 1, 2)
                    target = target.unsqueeze(0)
                else:
                    # xyzc->cxyz
                    maps = maps.permute(3, 0, 1, 2)
                    target = target.unsqueeze(0)
                    # xyzc->cxyz
                    kspace = kspace.permute(3, 0, 1, 2)

                # generate mask if not already generated
                breakpoint()
                if self.mask_func and self.mask is None:
                    _, y, z = self.kspace_shape
                    self.mask, self.mask_center = self.mask_func(
                        shape=(1, y, z, 1),
                        offset=None,
                        seed=self.mask_seed,
                    )
                    self.mask = torch.view_as_complex(self.mask)
                    self.mask= self.mask.squeeze(-1).unsqueeze(0) # shape: (1, 1, y, z)

                # apply mask to kspace (if specified)
                if self.mask is not None:
                    mask = self.mask[:, :, :, z_start:z_end] # shape: (1, 1, y, z)
                    kspace = mask * kspace  # mask is broadcasted to repeat across coil channel and x dim (512 base dim)
                    return DownsampledVolumeSample(kspace, maps, target, mask)
                else:
                    return VolumeSample(kspace, maps, target)

        except Exception as e:
            logger.error(f"Error loading slab {idx} from file {fp}: {e}")
            raise

    def _extract_kspace_slab(
        self,
        kspace_full: torch.Tensor,
        maps_full: torch.Tensor,
        maps_slab: torch.Tensor,
        z_start: int,
        z_end: int,
    ) -> torch.Tensor:
        """Extract k-space slab using proper physics: k-space -> image -> crop -> k-space.

        Args:
            kspace_full: Full k-space volume (X, Y, Z, C)
            maps_full: Full sensitivity maps (X, Y, Z, C) for backward operation
            maps_slab: Cropped sensitivity maps (X, Y, K, C) for forward operation
            z_start: Start Z index for slab
            z_end: End Z index for slab

        Returns:
            K-space slab (X, Y, K, C)
        """
        # Step 1: Convert full k-space to image space using full maps
        # xyzc->cxyz
        maps_full_reshaped = maps_full.permute(3, 0, 1, 2).unsqueeze(0)
        # xyzc->cxyz
        kspace_full_reshaped = kspace_full.permute(3, 0, 1, 2).unsqueeze(0)

        A_backward = SenseModel(maps_full_reshaped)
        image_full = A_backward.backward(kspace_full_reshaped)
        # bcxyz->bxyzc
        image_full = (
            image_full.permute(0, 2, 3, 4, 1).squeeze(0).squeeze(-1)
        )  # (X, Y, Z)

        # Step 2: Crop the slab from image space
        image_slab = image_full[:, :, z_start:z_end]  # (X, Y, K)

        # Step 3: Convert cropped image back to k-space using cropped maps
        # image_slab: (X, Y, K)
        image_slab_reshaped = image_slab.unsqueeze(0).unsqueeze(0)  # (1, 1, X, Y, K)
        # xyzc->cxyz
        maps_slab_reshaped = maps_slab.permute(3, 0, 1, 2).unsqueeze(
            0
        )  # (1, C, X, Y, K)

        A_forward = SenseModel(maps_slab_reshaped)
        kspace_slab = A_forward.forward(image_slab_reshaped)
        # bcxyz->bxyzc
        kspace_slab = kspace_slab.permute(0, 2, 3, 4, 1).squeeze(
            0
        )  # (X, Y, K, C)

        return kspace_slab
