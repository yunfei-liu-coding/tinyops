"""Gated RMSNorm: ``y = rmsnorm(x, weight, eps) * silu(gate)``."""
from __future__ import annotations

import torch

from .. import _ext


def rmsnorm_silu_mul(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Apply RMSNorm to ``x`` and gate the result with ``silu(gate)``.

    Qwen3.5 GDN output norm (``GatedRMSNorm``): reduction and gate run in fp32,
    and the product is cast back to ``x.dtype`` once at the end.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., hidden)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    gate : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``x``.
    weight : torch.Tensor
        Contiguous 1-D tensor of shape ``(hidden,)``, same dtype and device as ``x``.
    eps : float
        Small constant added to the mean of squares before ``rsqrt``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return _ext.get_namespace().rmsnorm_silu_mul(x, gate, weight, eps)
