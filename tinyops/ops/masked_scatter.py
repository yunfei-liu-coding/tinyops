"""Row-masked scatter (vision token injection, like ``Tensor.masked_scatter``)."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def masked_scatter(
    input: torch.Tensor,
    mask: torch.Tensor,
    source: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Scatter rows of ``source`` into the positions selected by ``mask``.

    Positions where ``mask`` is true receive consecutive rows of ``source`` in
    row-major order across all leading dimensions; all other rows are copied
    from ``input``.

    Parameters
    ----------
    input : torch.Tensor
        Contiguous tensor ``(..., H)`` on CPU or CUDA with dtype float32,
        float16 or bfloat16.
    mask : torch.Tensor
        Contiguous bool tensor of shape ``input.shape[:-1]`` (per-row mask) or
        ``input.shape`` (row-constant mask; the first element of each row is
        used, matching ``mask.expand_as(input)``).
    source : torch.Tensor
        Contiguous 2-D tensor ``(num_selected, H)`` with the same dtype and
        device as ``input``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``input``.

    Returns
    -------
    torch.Tensor
        Newly allocated tensor with ``input``'s shape, dtype and device.
    """
    return call_with_stream(stream, _ext.get_namespace().masked_scatter, input, mask, source)
