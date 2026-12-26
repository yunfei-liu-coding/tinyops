"""W4A16 AWQ linear layer."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def linear_w4a16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """AWQ W4A16 linear: ``y = x @ W^T + bias`` with int4 AWQ weights.

    ``W[n, k] = (q[k, n] - zp[k // G, n]) * scale[k // G, n]`` is dequantized
    from the AWQ int4 format, rounded to ``x``'s dtype (float16 / bfloat16)
    and multiplied with ``x`` using fp16/bf16 Tensor Cores with fp32
    accumulation. ``bias`` is added in fp32 and the result is rounded once to
    ``out_dtype``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous activation ``(..., K)`` on CPU or CUDA. float16 / bfloat16
        use the Tensor Core path; float32 uses a naive reference path (scales
        must have the same dtype as ``x``).
    qweight : torch.Tensor
        AWQ int4 weights ``int32 (K, N // 8)`` (see :func:`tinyops.quantize_awq_weight`).
    scales : torch.Tensor
        Per-group scales ``(K // G, N)`` with ``x``'s dtype; ``G`` is inferred
        as ``K // scales.shape[0]``.
    qzeros : torch.Tensor
        AWQ zero points ``int32 (K // G, N // 8)``.
    bias : torch.Tensor, optional
        1-D ``(N,)`` bias (float32 / float16 / bfloat16), same device.
    out_dtype : torch.dtype, optional
        Output dtype: float32 (default), float16 or bfloat16.

    Returns
    -------
    torch.Tensor
        Output tensor of shape ``x.shape[:-1] + (N,)`` with ``out_dtype``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().linear_w4a16,
        x,
        qweight,
        scales,
        qzeros,
        bias,
        out_dtype,
    )
