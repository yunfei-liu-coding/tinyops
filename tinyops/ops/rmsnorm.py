"""RMSNorm over the last dimension: ``y = x * rsqrt(mean(x^2) + eps) * weight``."""
from __future__ import annotations

import torch

from .. import _ext


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Apply RMSNorm over the last dimension of ``x``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., hidden)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    weight : torch.Tensor
        Contiguous 1-D tensor of shape ``(hidden,)``, same dtype and device as ``x``.
    eps : float
        Small constant added to the mean of squares before ``rsqrt``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return _ext.get_namespace().rmsnorm(x, weight, eps)
