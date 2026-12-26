"""Fused residual add + Gemma RMSNorm over the last dimension."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def add_gemma_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    inplace: bool = False,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute ``residual_out = x + residual`` and Gemma RMSNorm of it.

    ``residual_out`` is rounded to ``x.dtype`` (matching ``torch``'s add) and the
    normalization reads those rounded values, so the result matches
    ``gemma_rmsnorm(x + residual, weight, eps)``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., hidden)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    residual : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``x``.
    weight : torch.Tensor
        Contiguous 1-D tensor of shape ``(hidden,)``, same dtype and device as ``x``.
    eps : float
        Small constant added to the mean of squares before ``rsqrt``.
    inplace : bool, optional
        When true, ``residual`` is updated in place and returned as
        ``residual_out`` (no residual allocation).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    tuple of torch.Tensor
        ``(residual_out, normed)``, both with ``x``'s shape, dtype and device.
    """
    return call_with_stream(
        stream, _ext.get_namespace().add_gemma_rmsnorm, x, residual, weight, eps, inplace
    )
