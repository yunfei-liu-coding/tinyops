"""Gemma RMSNorm over the last dimension:
``y = x * rsqrt(mean(x^2) + eps) * (1 + weight)``."""
from __future__ import annotations

import torch

from .. import _ext


def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply Gemma's ``(1 + weight)`` RMSNorm over the last dimension of ``x``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., hidden)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    weight : torch.Tensor
        Contiguous 1-D tensor of shape ``(hidden,)``, same dtype and device as ``x``.
        Multiplied as ``(1 + weight)`` so a zero-initialized weight is the identity.
    eps : float
        Small constant added to the mean of squares before ``rsqrt``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return _ext.get_namespace().gemma_rmsnorm(x, weight, eps)
