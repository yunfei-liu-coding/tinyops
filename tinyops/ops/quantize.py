"""W8A8 int8 quantization / dequantization primitives."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def quantize_per_token(
    x: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token int8 quantization.

    For every row of ``x`` (leading dimensions flattened, last dim is the
    channel/token feature dim):
        scale = max(|x|) / 127
        q     = clamp(round_half_to_even(x / scale), -127, 127)
    All-zero rows yield ``scale = 0`` and ``q = 0``.

    Returns a tuple ``(q, scale)`` where ``q`` is ``int8`` with ``x``'s shape
    and ``scale`` is ``float32`` with shape ``x.shape[:-1]``.
    """
    return call_with_stream(stream, _ext.get_namespace().quantize_per_token, x)


def quantize_per_channel(
    w: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-channel (per-output-row) int8 weight quantization.

    ``w`` is a contiguous 2-D ``(N, K)`` tensor; each output channel (row) gets
    its own ``float32`` scale (``scale = max(|w[n]|) / 127``).

    Returns a tuple ``(q, scale)``: ``q`` is ``int8`` ``(N, K)``, ``scale`` is
    ``float32`` ``(N,)``.
    """
    return call_with_stream(stream, _ext.get_namespace().quantize_per_channel, w)


def dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_dtype: Optional[torch.dtype] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Dequantize int8: ``out = q * scale`` computed in fp32.

    Parameters
    ----------
    q : torch.Tensor
        Contiguous ``int8`` tensor of shape ``(..., K)``.
    scale : torch.Tensor
        Contiguous ``float32`` tensor with shape ``q.shape[:-1]`` (per-row /
        per-channel scale) or a scalar tensor (``numel == 1``, per-tensor).
    out_dtype : torch.dtype, optional
        Output dtype: float32 (default), float16 or bfloat16.
    """
    return call_with_stream(
        stream, _ext.get_namespace().dequantize, q, scale, out_dtype
    )


def quantize_per_token_group_int8(
    x: torch.Tensor,
    group_size: int = 128,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token per-group int8 quantization (W4A8 activation).

    ``x`` is a contiguous 2-D ``(M, K)`` tensor (float32 / float16 /
    bfloat16) with ``K % group_size == 0``. For every row ``m`` and group
    ``g`` of ``group_size`` contiguous channels::

        scale[m, g] = max_k |x[m, k]| / 127
        q[m, k]     = clamp(round_half_to_even(x[m, k] / scale[m, g]), -127, 127)

    All-zero groups yield ``scale = 0`` and ``q = 0``.

    Returns a tuple ``(q, scale)``: ``q`` is ``int8`` ``(M, K)``, ``scale`` is
    ``float32`` ``(M, K // group_size)``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().quantize_per_token_group_int8, x, group_size
    )
