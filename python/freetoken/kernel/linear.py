from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .backend import is_amd_strix_halo


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inference linear dispatch with a gfx1151 small-batch fast path."""
    if (
        x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and weight.dim() == 2
        and x.shape[-1] == weight.shape[1]
        and not x.requires_grad
        and not weight.requires_grad
        and (
            bias is None
            or (
                bias.is_contiguous()
                and bias.device == x.device
                and bias.dtype == x.dtype
                and bias.shape == (weight.shape[0],)
                and not bias.requires_grad
            )
        )
    ):
        rows = math.prod(x.shape[:-1])
        device_index = (
            x.device.index
            if x.device.index is not None
            else torch.cuda.current_device()
        )
        if 0 < rows <= 4 and is_amd_strix_halo(device_index):
            from .triton.small_batch_linear import small_batch_linear

            return small_batch_linear(x, weight, bias)
    return F.linear(x, weight, bias)


__all__ = ["linear"]
