"""Fused mHC head: RMSNorm + Linear + sigmoid gate + weighted stream sum."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def fused_hc_head(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float = 1e-6,
    hc_eps: float = 0.0,
    eps_outside_sqrt: bool = False,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Collapse ``hc`` hyper-connection streams into one hidden state.

    DeepSeek V4 / Ernie 5.5 ``hc_head`` (matches sglang's
    ``kernels/ops/layernorm/mhc_head.py::fused_hc_head``)::

        mean_sq = mean(x^2) over hc * hs
        rsqrt   = rsqrt(mean_sq + norm_eps)          # eps_outside_sqrt:
                                                     # 1 / (sqrt(mean_sq) + norm_eps)
        pre[c]  = sigmoid((x . hc_fn[c]) * rsqrt * hc_scale + hc_base[c]) + hc_eps
        y[..., d] = sum_c pre[c] * x[..., c, d]

    All math is accumulated in float32; ``y`` is rounded once to ``x``'s dtype.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(..., hc, hs)`` tensor on CPU or CUDA (float32, float16
        or bfloat16).
    hc_fn : torch.Tensor
        Contiguous float32 ``(hc, hc * hs)`` mixing matrix on the same device
        as ``x``.
    hc_scale : torch.Tensor
        Contiguous float32 tensor holding exactly 1 value (the gate scale).
    hc_base : torch.Tensor
        Contiguous float32 ``(hc,)`` gate bias.
    norm_eps : float
        Small constant added to the mean of squares, default ``1e-6``.
    hc_eps : float
        Constant added after the sigmoid gate, default ``0.0``.
    eps_outside_sqrt : bool
        When ``True``, normalize by ``1 / (sqrt(mean_sq) + norm_eps)`` instead
        of ``rsqrt(mean_sq + norm_eps)``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernels on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor of shape ``x.shape[:-2] + (hs,)`` with ``x``'s
        dtype and device.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().fused_hc_head,
        x,
        hc_fn,
        hc_scale,
        hc_base,
        float(norm_eps),
        float(hc_eps),
        bool(eps_outside_sqrt),
    )
