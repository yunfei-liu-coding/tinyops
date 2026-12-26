"""W4A8 AWQ linear layer."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def linear_w4a8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qweight: torch.Tensor,
    w_scales: torch.Tensor,
    w_qzeros: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """AWQ W4A8 linear: ``y = (x_q @ W_int8^T) scaled + bias``.

    The AWQ int4 weights are unpacked to int8 ``q - zp`` (exact, in [-15, 15])
    and multiplied with int8 activations using int8 Tensor Cores with exact
    int32 accumulation per k-tile. At each group boundary the int32 accumulator
    is converted to fp32 and scaled by ``w_scales[g, n] * x_scale``::

        y[m, n] = sum_g (sum_{k in g} x_q[m, k] * (q[k, n] - zp[g, n]))
                      * w_scales[g, n] * x_scale[m or (m, g)]  + bias[n]

    ``bias`` is added in fp32 and the result is rounded once to ``out_dtype``.
    The Tensor Core path requires ``group_size % 32 == 0``; other group sizes
    use a naive scalar kernel.

    Parameters
    ----------
    x_q : torch.Tensor
        Contiguous int8 activation ``(..., K)`` on CPU or CUDA (see
        :func:`tinyops.quantize_per_token_group_int8`).
    x_scale : torch.Tensor
        Contiguous float32 activation scale: ``(...,)`` per-token or
        ``(..., K // G)`` per-token per-group.
    qweight : torch.Tensor
        AWQ int4 weights ``int32 (K, N // 8)`` (see :func:`tinyops.quantize_awq_weight`).
    w_scales : torch.Tensor
        Contiguous float32 per-group weight scales ``(K // G, N)``; ``G`` is
        inferred as ``K // w_scales.shape[0]``.
    w_qzeros : torch.Tensor
        AWQ zero points ``int32 (K // G, N // 8)``.
    bias : torch.Tensor, optional
        1-D ``(N,)`` bias (float32 / float16 / bfloat16), same device.
    out_dtype : torch.dtype, optional
        Output dtype: float32 (default), float16 or bfloat16.

    Returns
    -------
    torch.Tensor
        Output tensor of shape ``x_q.shape[:-1] + (N,)`` with ``out_dtype``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().linear_w4a8,
        x_q,
        x_scale,
        qweight,
        w_scales,
        w_qzeros,
        bias,
        out_dtype,
    )
