"""W8A8 int8 linear: ``y = (x_q @ w_q.T) * (x_scale * w_scale) + bias``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def linear_w8a8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    out: Optional[torch.Tensor] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Apply a W8A8 int8 linear projection.

    The int8 dot products accumulate exactly in int32 (Tensor Core
    ``mma.sync.m16n8k32`` through CUTLASS when the shapes are 16-byte aligned,
    otherwise a naive int32 kernel), then the accumulator is converted to fp32
    once and scaled by ``x_scale[m] * w_scale[n]`` plus the optional bias, with
    a single rounding to ``out_dtype``.

    Parameters
    ----------
    x_q : torch.Tensor
        Contiguous ``int8`` tensor of shape ``(..., K)``; leading dimensions
        are flattened to ``M = prod(x_q.shape[:-1])``.
    x_scale : torch.Tensor
        Contiguous ``float32`` per-token scale of shape ``x_q.shape[:-1]``.
    w_q : torch.Tensor
        Contiguous ``int8`` weight of shape ``(N, K)``.
    w_scale : torch.Tensor
        Contiguous ``float32`` per-channel scale of shape ``(N,)``.
    bias : torch.Tensor, optional
        Contiguous ``(N,)`` bias (float32 / float16 / bfloat16), added in fp32.
    out_dtype : torch.dtype, optional
        Output dtype: float32 (default), float16 or bfloat16. When ``out`` is
        given and ``out_dtype`` is ``None``, ``out.dtype`` is used.
    out : torch.Tensor, optional
        Preallocated contiguous output tensor of shape
        ``x_q.shape[:-1] + (N,)``; written in place and returned (no allocation).

    Returns
    -------
    torch.Tensor
        Output tensor (newly allocated unless ``out`` is given).
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().linear_w8a8,
        x_q,
        x_scale,
        w_q,
        w_scale,
        bias,
        out_dtype,
        out,
    )
