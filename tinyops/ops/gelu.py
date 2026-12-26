"""Exact GELU activation: ``y = 0.5 * x * (1 + erf(x / sqrt(2)))``."""
from __future__ import annotations

import torch

from .. import _ext


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Apply exact GELU elementwise to ``x``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return _ext.get_namespace().gelu(x)
