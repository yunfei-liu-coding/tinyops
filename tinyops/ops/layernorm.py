"""LayerNorm over the last dimension:
``y = (x - mean(x)) * rsqrt(var(x) + eps) * weight + bias``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def layernorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Apply LayerNorm over the last dimension of ``x``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., hidden)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    weight : torch.Tensor
        Contiguous 1-D tensor of shape ``(hidden,)``, same dtype and device as ``x``.
    bias : torch.Tensor
        Contiguous 1-D tensor of shape ``(hidden,)``, same dtype and device as ``x``.
    eps : float
        Small constant added to the variance before ``rsqrt``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return call_with_stream(stream, _ext.get_namespace().layernorm, x, weight, bias, eps)
