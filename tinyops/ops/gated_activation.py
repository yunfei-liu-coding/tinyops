"""Gated activation: ``y = act(gate) * up`` with ``x`` split in half along the last dim."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream

_ACTIVATIONS = ("silu", "gelu", "gelu_tanh")


def gated_activation(
    x: torch.Tensor,
    activation: str = "silu",
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Activate the first half of ``x`` and multiply it by the second half.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., 2 * N)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16. The last dimension holds ``[gate, up]``.
    activation : str
        Activation applied to the gate half: ``"silu"``, ``"gelu"`` (exact) or
        ``"gelu_tanh"`` (tanh approximation). pi0.5's gated MLP uses ``"gelu"``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor of shape ``(..., N)`` with the same dtype and
        device as ``x``.
    """
    return call_with_stream(stream, _ext.get_namespace().gated_activation, x, activation)


def gelu_and_mul(
    x: torch.Tensor, *, stream: Optional[torch.cuda.Stream] = None
) -> torch.Tensor:
    """Gated exact GELU: ``gelu(x[..., :N]) * x[..., N:]``."""
    return call_with_stream(stream, _ext.get_namespace().gelu_and_mul, x)


def gelu_tanh_and_mul(
    x: torch.Tensor, *, stream: Optional[torch.cuda.Stream] = None
) -> torch.Tensor:
    """Gated tanh-approximate GELU: ``gelu_tanh(x[..., :N]) * x[..., N:]``."""
    return call_with_stream(stream, _ext.get_namespace().gelu_tanh_and_mul, x)
