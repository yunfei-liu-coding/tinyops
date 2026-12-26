"""L2 normalization over the last dimension: ``y = x * rsqrt(sum(x^2) + eps)``."""
from __future__ import annotations

import torch

from .. import _ext


def l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize ``x`` along its last dimension.

    Used for per-head Q/K normalization in Qwen3.5's GatedDeltaNet.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., D)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    eps : float
        Small constant added to the sum of squares before ``rsqrt``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return _ext.get_namespace().l2_norm(x, eps)
