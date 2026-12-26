"""Bilinear position-embedding gather: weighted sum of 4 corner rows."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def bilinear_pos_embed(
    pos_weight: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Gather a bilinear interpolation of the learned position embedding.

    Computes ``out[n, :] = sum_{c=0..3} weights[c, n] * pos_weight[indices[c, n], :]``
    in fp32 with a single output rounding.

    Parameters
    ----------
    pos_weight : torch.Tensor
        Contiguous 2-D tensor ``(num_pos, hidden)`` on CPU or CUDA with dtype
        float32, float16 or bfloat16.
    indices : torch.Tensor
        Contiguous int32 / int64 tensor ``(4, N)`` on the same device as
        ``pos_weight``; values must lie in ``[0, num_pos)`` (no per-element
        bounds check, for CUDA Graph compatibility).
    weights : torch.Tensor
        Contiguous floating tensor ``(4, N)`` on the same device as
        ``pos_weight`` (cast to float32 internally).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``pos_weight``.

    Returns
    -------
    torch.Tensor
        Newly allocated tensor ``(N, hidden)`` with ``pos_weight``'s dtype and device.
    """
    return call_with_stream(
        stream, _ext.get_namespace().bilinear_pos_embed, pos_weight, indices, weights
    )
