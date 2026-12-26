"""Separate-input SwiGLU: ``y = silu(gate) * up``."""
from __future__ import annotations

import torch

from .. import _ext


def silu_and_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``silu(gate) * up`` for independently allocated ``gate`` / ``up``.

    Qwen3 / Qwen3.5 SwiGLU MLPs project gate and up separately, unlike the fused
    ``[gate, up]`` layout expected by :func:`tinyops.gated_activation`.

    Parameters
    ----------
    gate : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.
    up : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``gate``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``gate``.
    """
    return _ext.get_namespace().silu_and_mul(gate, up)
