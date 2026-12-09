from typing import NamedTuple
import torch

class VolumeSample(NamedTuple):
    kspace: torch.Tensor
    maps: torch.Tensor
    target: torch.Tensor


class DownsampledVolumeSample(NamedTuple):
    kspace: torch.Tensor
    maps: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor