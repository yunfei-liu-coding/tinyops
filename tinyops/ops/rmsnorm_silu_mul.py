"""Gated RMSNorm: ``y = rmsnorm(x, weight, eps) * silu(gate)``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def rmsnorm_silu_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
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
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return call_with_stream(stream, _ext.get_namespace().rmsnorm_silu_mul, x, gate, weight, eps)
