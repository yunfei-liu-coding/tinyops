"""Sinusoidal timestep embedding for flow matching (pi0.5)."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def sinusoidal_time_embed(
    time: torch.Tensor,
    dimension: int,
    *,
    min_period: float = 4e-3,
    max_period: float = 4.0,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Sinusoidal timestep embedding matching pi0.5's flow-matching scheduler.

    With ``half = dimension // 2``::

        fraction[k] = k / (half - 1)   (0 when half == 1)
        period[k]   = min_period * (max_period / min_period) ** fraction[k]
        scaling[k]  = 2 * pi / period[k]
        out[b, k]         = sin(scaling[k] * time[b])
        out[b, half + k]  = cos(scaling[k] * time[b])

    computed in float32 and cast to ``time.dtype``. Combined with two biased
    :func:`tinyops.linear` layers and :func:`tinyops.silu` it forms pi0.5's time
    MLP (``sinusoidal -> Linear -> SiLU -> Linear -> SiLU``).

    Parameters
    ----------
    time : torch.Tensor
        Contiguous 1-D tensor ``(B,)`` on CPU or CUDA with dtype float32,
        float16 or bfloat16.
    dimension : int
        Positive even output width.
    min_period : float
        Smallest period (pi0.5 default ``4e-3``), must be > 0.
    max_period : float
        Largest period (pi0.5 default ``4.0``), must be > 0.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``time``.

    Returns
    -------
    torch.Tensor
        Newly allocated tensor of shape ``(B, dimension)`` with ``time``'s dtype
        and device.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().sinusoidal_time_embed,
        time,
        int(dimension),
        float(min_period),
        float(max_period),
    )
