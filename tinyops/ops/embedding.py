"""Embedding lookup: ``out[i, :] = weight[indices[i], :]``."""
from __future__ import annotations

import torch

from .. import _ext


def embedding(weight: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather rows of ``weight`` by ``indices``.

    Parameters
    ----------
    weight : torch.Tensor
        Contiguous 2-D tensor of shape ``(vocab, hidden)`` on CPU or CUDA with
        dtype float32, float16 or bfloat16.
    indices : torch.Tensor
        Contiguous int32 or int64 tensor of any shape on the same device as
        ``weight``. Every value must lie in ``[0, vocab)``.

    Returns
    -------
    torch.Tensor
        A newly allocated tensor of shape ``indices.shape + (hidden,)`` with the
        same dtype and device as ``weight``.
    """
    return _ext.get_namespace().embedding(weight, indices)
