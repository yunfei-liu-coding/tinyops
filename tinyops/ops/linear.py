"""Linear layer: ``y = x @ weight.T + bias``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Apply a linear projection ``y = x @ weight.T + bias``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(..., K)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16. Leading dimensions are flattened to
        ``M = prod(x.shape[:-1])``.
    weight : torch.Tensor
        Contiguous tensor of shape ``(N, K)`` with the same dtype and device
        as ``x``.
    bias : torch.Tensor, optional
        Contiguous tensor of shape ``(N,)`` with the same dtype and device as
        ``x``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor of shape ``x.shape[:-1] + (N,)`` with the same
        dtype and device as ``x``. On CUDA the GEMM uses CUTLASS (fp16 / bf16
        Tensor Cores with fp32 accumulation, fp32 SIMT for float32) when
        available and the tensors satisfy 128-bit alignment; otherwise a naive
        fp32-accumulating kernel is used. The bias is added in fp32 inside the
        GEMM epilogue (single output rounding).
    """
    return call_with_stream(stream, _ext.get_namespace().linear, x, weight, bias)
