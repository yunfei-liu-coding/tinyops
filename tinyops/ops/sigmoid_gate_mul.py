"""Sigmoid output gating: ``y = x * sigmoid(gate)``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def sigmoid_gate_mul(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Multiply ``x`` by ``sigmoid(gate)``.

    Used for the Qwen3.5 full-attention output gate.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.
    gate : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``x``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return call_with_stream(stream, _ext.get_namespace().sigmoid_gate_mul, x, gate)
