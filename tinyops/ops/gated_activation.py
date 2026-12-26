"""Gated activation: ``y = act(gate) * up`` with ``x`` split in half along the last dim."""
from __future__ import annotations

import torch

from .. import _ext

_ACTIVATIONS = ("silu", "gelu", "gelu_tanh")


def gated_activation(x: torch.Tensor, activation: str = "silu") -> torch.Tensor:
    """Activate the first half of ``x`` and multiply it by the second half.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., 2 * N)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16. The last dimension holds ``[gate, up]``.
    activation : str
        Activation applied to the gate half: ``"silu"``, ``"gelu"`` (exact) or
        ``"gelu_tanh"`` (tanh approximation). pi0.5's gated MLP uses ``"gelu"``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor of shape ``(..., N)`` with the same dtype and
        device as ``x``.
    """
    return _ext.get_namespace().gated_activation(x, activation)
