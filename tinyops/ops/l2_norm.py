"""L2 normalization over the last dimension: ``y = x * rsqrt(sum(x^2) + eps)``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def l2_norm(
    x: torch.Tensor,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """L2-normalize ``x`` along its last dimension.

    Used for per-head Q/K normalization in Qwen3.5's GatedDeltaNet.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., D)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    eps : float
        Small constant added to the sum of squares before ``rsqrt``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return call_with_stream(stream, _ext.get_namespace().l2_norm, x, eps)
