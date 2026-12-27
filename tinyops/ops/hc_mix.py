"""Qwen4 mHC low-rank mix: down -> silu(/hc) -> up -> sigmoid -> stream average."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def hc_mix(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Low-rank gate mix over ``hc`` hyper-connection streams.

    With ``K = hc * hs`` (``x`` is ``(..., K)``, ``w_down`` is ``(L, K)``,
    ``w_up`` is ``(K, L)``)::

        a = (x @ w_down^T) / hc              # fp32 accumulation
        t = cast(silu(a))                    # rounded to x's dtype
        g = sigmoid(t @ w_up^T)              # fp32 accumulation
        y = mean_hc(g * x.reshape(..., hc, hs))

    The intermediate ``t`` is rounded to ``x``'s dtype before the up GEMM
    (matching sglang's ``fused_hc_mix``) and the final result is rounded once
    to ``x``'s dtype.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., hc * hidden)`` on CPU or CUDA with
        dtype float32, float16 or bfloat16.
    w_down : torch.Tensor
        Contiguous ``(lowrank, hc * hidden)`` down-projection weight (same
        dtype and device as ``x``, e.g. ``input_mix_weight_down.weight``).
    w_up : torch.Tensor
        Contiguous ``(hc * hidden, lowrank)`` up-projection weight (same dtype
        and device as ``x``, e.g. ``input_mix_weight_up.weight``).
    hc : int
        Number of hyper-connection streams (``>= 1``, must divide ``x``'s last
        dimension; 4 for Qwen4).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernels on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor of shape ``(..., hc * hidden // hc)`` with
        ``x``'s dtype and device.
    """
    return call_with_stream(stream, _ext.get_namespace().hc_mix, x, w_down, w_up, int(hc))
