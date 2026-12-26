"""Separate-input SwiGLU: ``y = silu(gate) * up``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def silu_and_mul(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Compute ``silu(gate) * up`` for independently allocated ``gate`` / ``up``.

    Qwen3 / Qwen3.5 SwiGLU MLPs project gate and up separately, unlike the fused
    ``[gate, up]`` layout expected by :func:`tinyops.gated_activation`.

    Parameters
    ----------
    gate : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.
    up : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``gate``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``gate``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``gate``.
    """
    return call_with_stream(stream, _ext.get_namespace().silu_and_mul, gate, up)
