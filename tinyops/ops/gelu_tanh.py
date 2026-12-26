"""Tanh-approximate GELU: ``y = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))``."""
from __future__ import annotations

import torch

from .. import _ext


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Apply tanh-approximate GELU elementwise to ``x``.

    Matches ``torch.nn.functional.gelu(x, approximate="tanh")``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return _ext.get_namespace().gelu_tanh(x)
