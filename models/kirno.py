"""
Neural Operator for 3D MRI reconstruction.

Architecture :
  1. reduce: multi-coil k-space -> single-channel image
  2. FFT: image -> single-channel k-space
  3. KNO: k-space inpainting via neural operator + skip connection
  4. expand: single-channel -> multi-coil k-space (via IFFT + sens_maps + FFT)
  5. Cascade refinement blocks (image-space NO + data consistency)
"""

import math
from typing import List, Tuple, Optional, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.udno3d import UDNO3D
from meddlr.forward.mri import oF

torch.use_deterministic_algorithms(False)


# ============================================================
# Helper functions
# ============================================================

def reduce(k: torch.Tensor, maps: torch.Tensor):
    """
    multi-coil k-space -> single-channel image (coil-combined)
    (B, C, X, Y, Z) complex -> (B, 1, X, Y, Z, 2) real
    """
    assert k.ndim == 5
    assert maps.ndim == 6
    maps_complex = torch.view_as_complex(maps)
    i = oF.ifftnc(k, (-3, -2, -1)) * maps_complex.conj()
    i_red = i.sum(1, keepdim=True)
    return torch.view_as_real(i_red)


def expand(i: torch.Tensor, maps: torch.Tensor):
    """
    single-channel image -> multi-coil k-space
    (B, 1, X, Y, Z, 2) real -> (B, C, X, Y, Z) complex
    """
    assert i.ndim == 6
    i_complex = torch.view_as_complex(i)
    maps_complex = torch.view_as_complex(maps)
    return oF.fftnc(i_complex * maps_complex, (-3, -2, -1))


def fft3c(x_real: torch.Tensor) -> torch.Tensor:
    """Centered 3D FFT: (B, 1, X, Y, Z, 2) -> (B, 1, X, Y, Z, 2)"""
    return torch.view_as_real(oF.fftnc(torch.view_as_complex(x_real), (-3, -2, -1)))


def ifft3c(k_real: torch.Tensor) -> torch.Tensor:
    """Centered 3D IFFT: (B, 1, X, Y, Z, 2) -> (B, 1, X, Y, Z, 2)"""
    return torch.view_as_real(oF.ifftnc(torch.view_as_complex(k_real), (-3, -2, -1)))


# ============================================================
# NormUDNO3D - with basis_type
# ============================================================

class NormUDNO3D(nn.Module):
    def __init__(
        self,
        chans: int,
        num_pool_layers: int,
        radius_cutoff: float,
        in_shape: Tuple[int, int, int],
        kernel_shape: Tuple[int, int, int],
        in_chans: int = 2,
        out_chans: int = 2,
        drop_prob: float = 0.0,
        basis_type: str = "morlet3d",
        cascade_kernel_shape: tuple = None,
        cascade_radius_cutoff: float = None,
        cascade_basis_type: str = None,
    ):
        super().__init__()
        self.udno3d = UDNO3D(
            in_chans=in_chans, out_chans=out_chans, radius_cutoff=radius_cutoff,
            chans=chans, num_pool_layers=num_pool_layers, drop_prob=drop_prob,
            in_shape=in_shape, kernel_shape=kernel_shape, basis_type=basis_type,
        )

    def complex_to_chan_dim(self, x):
        b, c, d, h, w, two = x.shape
        assert two == 2
        return x.permute(0, 5, 1, 2, 3, 4).reshape(b, 2 * c, d, h, w)

    def chan_complex_to_last_dim(self, x):
        b, c2, d, h, w = x.shape
        assert c2 % 2 == 0
        c = c2 // 2
        return x.view(b, 2, c, d, h, w).permute(0, 2, 3, 4, 5, 1).contiguous()

    def norm(self, x):
        b, c, d, h, w = x.shape
        x = x.view(b, 2, c // 2 * d * h * w)
        mean = x.mean(dim=2).view(b, 2, 1, 1, 1)
        std = x.std(dim=2).view(b, 2, 1, 1, 1)
        x = x.view(b, c, d, h, w)
        return (x - mean) / std, mean, std

    def unnorm(self, x, mean, std):
        return x * std + mean

    def pad(self, x):
        _, _, d, h, w = x.shape
        d_mult = ((d - 1) | 15) + 1
        h_mult = ((h - 1) | 15) + 1
        w_mult = ((w - 1) | 15) + 1
        d_pad = [math.floor((d_mult - d) / 2), math.ceil((d_mult - d) / 2)]
        h_pad = [math.floor((h_mult - h) / 2), math.ceil((h_mult - h) / 2)]
        w_pad = [math.floor((w_mult - w) / 2), math.ceil((w_mult - w) / 2)]
        x = F.pad(x, w_pad + h_pad + d_pad)
        return x, (d_pad, h_pad, w_pad, d_mult, h_mult, w_mult)

    def unpad(self, x, d_pad, h_pad, w_pad, d_mult, h_mult, w_mult):
        return x[..., d_pad[0]:d_mult - d_pad[1], h_pad[0]:h_mult - h_pad[1], w_pad[0]:w_mult - w_pad[1]]

    def forward(self, x):
        if not x.shape[-1] == 2:
            raise ValueError("Last dimension must be 2 for complex.")
        
        orig_shape = x.shape[2:5]  # 记住原始 (D, H, W)
        
        x = self.complex_to_chan_dim(x)
        x, mean, std = self.norm(x)
        x, pad_sizes = self.pad(x)
        x = self.udno3d(x)
        x = self.unpad(x, *pad_sizes)
        
        # 修复 DISCO 偶数 kernel 导致的尺寸缩水
        if x.shape[2:] != orig_shape:
            x = F.interpolate(x, size=orig_shape, mode='trilinear', align_corners=False)
        
        x = self.unnorm(x, mean, std)
        x = self.chan_complex_to_last_dim(x)
        return x


# ============================================================
# NOkVarnet3D
# ============================================================

class NOkVarnet3D(nn.Module):
    """
    Pipeline (2D paper Eq 4-5):
      reduce -> FFT -> KNO + skip -> IFFT -> expand -> cascades(reduce -> iNO -> expand + DC)
    """

    def __init__(
        self,
        num_cascades: int = 4,
        sens_chans: int = 8,
        sens_pools: int = 4,
        chans: int = 18,
        pools: int = 4,
        radius_cutoff: float = 0.01,
        kernel_shape: Tuple[int, int, int] = (3, 3, 3),
        in_shape: Tuple[int, int, int] = (256, 256, 160),
        drop_prob: float = 0.0,
        reduction_method: Literal["rss"] = "rss",
        skip_method: Literal["replace", "add"] = "add",
        use_provided_maps: bool = True,
        basis_type: str = "morlet3d",
        cascade_kernel_shape: tuple = None,
        cascade_radius_cutoff: float = None,
        cascade_basis_type: str = None,
        **kwargs,
    ):
        super().__init__()
        self.use_provided_maps = use_provided_maps
        self.skip_method = skip_method
        # Cascade defaults
        c_ks = cascade_kernel_shape if cascade_kernel_shape is not None else kernel_shape
        c_rc = cascade_radius_cutoff if cascade_radius_cutoff is not None else radius_cutoff
        c_bt = cascade_basis_type if cascade_basis_type is not None else basis_type

        # KNO: operates in k-space
        self.kno = NormUDNO3D(
            chans=chans, num_pool_layers=pools, radius_cutoff=radius_cutoff,
            in_shape=in_shape, kernel_shape=kernel_shape,
            in_chans=2, out_chans=2, drop_prob=drop_prob, basis_type=basis_type,
        )

        # Cascade iNOs: operate in image space (can use different config)
        self.cascades = nn.ModuleList([
            Block(NormUDNO3D(
                chans=chans, num_pool_layers=pools, radius_cutoff=c_rc,
                in_shape=in_shape, kernel_shape=c_ks,
                in_chans=2, out_chans=2, drop_prob=drop_prob, basis_type=c_bt,
            ))
            for _ in range(num_cascades)
        ])

    def forward(self, masked_kspace, maps, mask, num_low_frequencies=None):
        # --- Sensitivity maps ---
        if self.use_provided_maps and maps is not None:
            if maps.is_complex():
                sens_maps = maps
                sens_maps_real = torch.view_as_real(maps)
            else:
                assert maps.ndim == 6 and maps.shape[-1] == 2
                sens_maps_real = maps
                sens_maps = torch.view_as_complex(maps)
        else:
            raise ValueError("This model requires provided sensitivity maps.")

        # Step 1: reduce → single-channel image (B, 1, D, H, W, 2)
        x_image = reduce(masked_kspace, sens_maps_real)

        # Step 2: FFT → single-channel k-space (B, 1, D, H, W, 2)
        k_reduced = fft3c(x_image)

        # Step 3: KNO inpainting in k-space
        if self.skip_method == "add":
            k_inpainted = k_reduced + self.kno(k_reduced)
        else:
            k_inpainted = self.kno(k_reduced)

        # Step 4: IFFT → image, then expand → multi-coil k-space
        x_inpainted = ifft3c(k_inpainted)
        kspace_pred = expand(x_inpainted, sens_maps_real)

        # Step 5: Cascade refinement
        for cascade in self.cascades:
            kspace_pred = cascade(kspace_pred, masked_kspace, mask, sens_maps)

        # Step 6: Final image
        combined_spatial = reduce(kspace_pred, sens_maps_real)
        return torch.view_as_complex(combined_spatial)


# ============================================================
# Block — cascade refinement (reduce → iNO → expand + DC)
# ============================================================

class Block(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.dc_weight = nn.Parameter(torch.ones(1))

    def forward(self, k_curr, k_ref, mask, maps):
        maps_real = torch.view_as_real(maps) if maps.is_complex() else maps

        i_red = reduce(k_curr, maps_real)
        i_out = self.model(i_red)
        
        # 兜底尺寸不匹配
        if i_out.shape[2:5] != i_red.shape[2:5]:
            c = torch.view_as_complex(i_out)
            c = F.interpolate(c.real, size=i_red.shape[2:5], mode='trilinear', align_corners=False) \
                + 1j * F.interpolate(c.imag, size=i_red.shape[2:5], mode='trilinear', align_corners=False)
            i_out = torch.view_as_real(c)
        
        k_out = expand(i_out, maps_real)
        zero = torch.zeros_like(k_curr)
        soft_dc = torch.where(mask.real.bool(), k_curr - k_ref, zero) * self.dc_weight
        return k_curr - soft_dc - k_out


if __name__ == "__main__":
    x = torch.rand(size=(1, 8, 64, 64, 64), dtype=torch.complex64)
    f = NOkVarnet3D()
    y = f(
        x,
        torch.zeros_like(x, dtype=torch.complex64),
        torch.ones_like(x, dtype=torch.bool),
    )
    print(y.shape)