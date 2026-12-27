"""Qwen4 mHC gated-residual combine (and its fusion with per-branch GemmaRMSNorm)."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def hc_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Gated-residual write-back for ``hc`` hyper-connection streams.

    With ``hs = residual.shape[-1] // hc``::

        g[..., c] = 2 * sigmoid(normed_residual @ inject_weight[c]^T / hc)
        out[..., c * hs + i] = residual[..., c * hs + i] + g[..., c] * block_output[..., i]

    All math is accumulated in float32 and rounded once to ``residual``'s dtype
    (matching sglang's ``GatedResidual._combine_compute`` / ``hc_combine``).

    Parameters
    ----------
    block_output : torch.Tensor
        Contiguous ``(..., hs)`` sublayer output on CPU or CUDA (float32,
        float16 or bfloat16).
    residual : torch.Tensor
        Contiguous ``(..., hc * hs)`` hyper-connection streams (same dtype and
        device as ``block_output``).
    normed_residual : torch.Tensor
        Contiguous ``(..., hc * hs)`` normalized streams feeding the gate (same
        shape, dtype and device as ``residual``).
    inject_weight : torch.Tensor
        Contiguous ``(hc, hc * hs)`` gate projection weight (``block_inject_weight``).
    hc : int
        Number of hyper-connection streams (``>= 1``, must divide ``residual``'s
        last dimension; 4 for Qwen4).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernels on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as
        ``residual``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().hc_combine,
        block_output,
        residual,
        normed_residual,
        inject_weight,
        int(hc),
    )


def hc_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    hc: int,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused mHC combine + per-branch GemmaRMSNorm.

    Equivalent to ``combined = hc_combine(...)`` followed by
    ``grouped_gemma_rmsnorm(combined, norm_weight, group_size=hs, eps=eps)``,
    where the RMSNorm reads ``combined`` rounded to the input dtype (matching
    sglang's ``hc_combine_norm`` / decode ``hc_combine_apply_norm``).

    Parameters
    ----------
    block_output, residual, normed_residual, inject_weight, hc, stream
        See :func:`hc_combine`.
    norm_weight : torch.Tensor
        Contiguous 1-D ``(hc * hs,)`` Gemma RMSNorm weight (scales ``1 + weight``),
        same dtype and device as ``residual``.
    eps : float
        Small constant added to each branch's mean of squares, default ``1e-6``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(combined, normalized)``, both with the shape, dtype and device of
        ``residual``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().hc_combine_norm,
        block_output,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        int(hc),
        float(eps),
    )
