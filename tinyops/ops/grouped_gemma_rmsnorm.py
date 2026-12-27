"""Grouped Gemma RMSNorm over the last dimension.

The last dimension ``H`` is split into groups of ``group_size`` elements and
variance is computed per (token, group) chunk::

    y[..., i] = x[..., i] * rsqrt(mean_{j in group(i)}(x[..., j]^2) + eps)
                * (1 + weight[i])

With ``group_size == H`` this reduces to :func:`tinyops.gemma_rmsnorm`. Used by
Qwen4 mHC (``hc * hidden`` split into ``hc`` groups of ``hidden``) and PLE.
"""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Apply Gemma's ``(1 + weight)`` RMSNorm per group of ``group_size``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., hidden)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16; ``hidden % group_size == 0``.
    weight : torch.Tensor
        Contiguous 1-D tensor of shape ``(hidden,)``, same dtype and device as
        ``x``. Each group ``g`` multiplies its slice with
        ``1 + weight[g * group_size : (g + 1) * group_size]``.
    group_size : int
        Elements per variance group; must be > 0 and divide ``hidden``. With
        ``group_size == hidden`` the result equals :func:`tinyops.gemma_rmsnorm`.
    eps : float
        Small constant added to the mean of squares before ``rsqrt``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor with the same shape, dtype and device as ``x``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().grouped_gemma_rmsnorm, x, weight, int(group_size), eps
    )
