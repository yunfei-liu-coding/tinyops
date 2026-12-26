"""Flow-matching Euler update: y = x + dt * v (pi0.5 action expert)."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def flow_update(
    x: torch.Tensor,
    v: torch.Tensor,
    dt: float,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Apply one flow-matching Euler step ``y = x + dt * v``.

    Used between the denoise steps of pi0.5's action expert. The update is
    computed in float32 and rounded once to ``x.dtype``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor on CPU or CUDA with dtype float32, float16 or bfloat16.
    v : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``x``.
    dt : float
        Scalar step size (signed).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        Newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return call_with_stream(stream, _ext.get_namespace().flow_update, x, v, float(dt))
