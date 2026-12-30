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


def hc_mix_int8(
    x: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_s: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_s: torch.Tensor,
    hc: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """``hc_mix`` with per-row symmetric int8 weights (W8A16).

    ``w_down_q`` is ``(lowrank, K)`` int8 with float32 row scales ``w_down_s``
    ``(lowrank,)``; ``w_up_q`` is ``(K, lowrank)`` int8 with row scales
    ``w_up_s`` ``(K,)``. Activations keep ``x``'s dtype (float32/float16/bf16).
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().hc_mix_int8,
        x,
        w_down_q,
        w_down_s,
        w_up_q,
        w_up_s,
        int(hc),
    )


def fused_hc_mix_int8(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_s: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_s: torch.Tensor,
    hc: int,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``grouped_gemma_rmsnorm`` + ``hc_mix_int8``; returns ``(normed, mixed)``."""
    return call_with_stream(
        stream,
        _ext.get_namespace().fused_hc_mix_int8,
        x,
        norm_weight,
        w_down_q,
        w_down_s,
        w_up_q,
        w_up_s,
        int(hc),
        float(eps),
    )
