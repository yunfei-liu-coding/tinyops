"""Fused embedding lookup + masked visual-token injection."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def masked_embedding_lookup(
    weight: torch.Tensor,
    indices: torch.Tensor,
    mask: torch.Tensor,
    source: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Embedding lookup with masked rows replaced by consecutive ``source`` rows.

    Over the row-major flattened token positions ``r`` of ``indices``::

        out[r, :] = source[k, :]          if mask[r]
                  = weight[indices[r], :]  otherwise

    where ``k`` is the number of ``True`` entries in ``mask`` before ``r``. This
    is equivalent to ``masked_scatter(embedding(weight, indices), mask, source)``
    in a single pass, avoiding the intermediate embedding write/read (vision
    token injection in Qwen3-VL / Qwen3.5).

    Parameters
    ----------
    weight : torch.Tensor
        Contiguous 2-D tensor of shape ``(vocab, hidden)`` on CPU or CUDA with
        dtype float32, float16 or bfloat16.
    indices : torch.Tensor
        Contiguous int32 or int64 tensor of any shape on the same device as
        ``weight``. Values at ``mask == False`` positions must lie in
        ``[0, vocab)``.
    mask : torch.Tensor
        Contiguous bool tensor with the same shape as ``indices``, on the same
        device as ``weight``.
    source : torch.Tensor
        Contiguous 2-D tensor ``(num_selected, hidden)`` with the same dtype and
        device as ``weight``. Must contain at least as many rows as there are
        ``True`` entries in ``mask``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``weight``.

    Returns
    -------
    torch.Tensor
        Newly allocated tensor of shape ``indices.shape + (hidden,)`` with
        ``weight``'s dtype and device.
    """
    return call_with_stream(
        stream, _ext.get_namespace().masked_embedding_lookup, weight, indices, mask, source
    )
