"""Embedding lookup: ``out[i, :] = weight[indices[i], :]``."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def embedding(
    weight: torch.Tensor,
    indices: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Gather rows of ``weight`` by ``indices``.

    Parameters
    ----------
    weight : torch.Tensor
        Contiguous 2-D tensor of shape ``(vocab, hidden)`` on CPU or CUDA with
        dtype float32, float16 or bfloat16.
    indices : torch.Tensor
        Contiguous int32 or int64 tensor of any shape on the same device as
        ``weight``. Every value must lie in ``[0, vocab)``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``weight``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor of shape ``indices.shape + (hidden,)`` with the
        same dtype and device as ``weight``.
    """
    return call_with_stream(stream, _ext.get_namespace().embedding, weight, indices)
