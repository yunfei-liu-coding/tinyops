"""FP8 / MXFP8 quantization and scaled GEMM operators."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int = 128,
    eps: float = 1e-10,
    scale_ue8m0: bool = False,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token-group FP8 (E4M3FN) quantization along the last dimension.

    ``scale = max(amax, eps) / 448`` (or rounded up to a power of two when
    ``scale_ue8m0=True``), ``q = clamp(x / scale, -448, 448)`` cast to
    ``torch.float8_e4m3fn``. Returns ``(q, scale)`` with ``scale`` fp32 of
    shape ``x.shape[:-1] + (D / group_size,)``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().per_token_group_quant_fp8,
        x,
        group_size,
        eps,
        scale_ue8m0,
    )


def fp8_scaled_mm(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Scaled FP8 GEMM: ``y = (x_q @ w_q.T) * x_scale * w_scale + bias``.

    ``x_q`` is ``(M, K)`` and ``w_q`` is ``(N, K)`` float8_e4m3fn; scales are
    fp32 scalar or per-row ``(M,)`` / per-column ``(N,)``. Implemented with a
    software dequantizing fallback (fp32 accumulation) so it runs on any CUDA
    architecture; native FP8 Tensor Cores require SM90+. ``out_dtype`` defaults
    to ``torch.bfloat16``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().fp8_scaled_mm,
        x_q,
        x_scale,
        w_q,
        w_scale,
        bias,
        out_dtype,
    )


def mxfp8_group_quant(
    x: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 group quantization (OCP 1x32 block, E8M0 scale).

    Per 32-element block along the last dimension:
    ``scale = 2^ceil(log2(max(amax, 2^-126) / 448))`` stored as biased E8M0
    uint8 in ``[0, 254]``; ``q = clamp(x / scale, -448, 448)`` cast to
    ``torch.float8_e4m3fn``. Returns ``(q, scale)``.
    """
    return call_with_stream(stream, _ext.get_namespace().mxfp8_group_quant, x)


def mxfp8_dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Dequantize MXFP8: ``out = float(q) * 2^(int(scale) - 127)``.

    ``q`` is float8_e4m3fn ``(..., D)`` and ``scale`` uint8 ``(..., D / 32)``;
    ``out_dtype`` defaults to ``torch.bfloat16``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().mxfp8_dequantize,
        q,
        scale,
        out_dtype,
    )
