"""Sigmoid output gating: ``y = x * sigmoid(gate)``."""
from __future__ import annotations

import torch

from .. import _ext


def sigmoid_gate_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Multiply ``x`` by ``sigmoid(gate)``.

    Used for the Qwen3.5 full-attention output gate.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.
    gate : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return _ext.get_namespace().sigmoid_gate_mul(x, gate)
