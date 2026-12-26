"""SiLU (swish) activation: ``y = x * sigmoid(x)``."""
from __future__ import annotations

import torch

from .. import _ext


def silu(x: torch.Tensor) -> torch.Tensor:
    """Compute the SiLU activation elementwise.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return _ext.get_namespace().silu(x)
