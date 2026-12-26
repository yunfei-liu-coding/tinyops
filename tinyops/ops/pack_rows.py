"""Varlen row packing: compact padded (B, S, ...) rows down to valid rows."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def pack_rows(
    x: torch.Tensor,
    mask: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact the valid rows of a padded token batch into ragged rows.

    Mirrors phyai ``pack_rows(valid, *tensors)`` for a single tensor: the True
    entries of ``mask (B, S)`` select rows of ``x (B, S, ...)`` in row-major
    order, producing ``packed (N_kept, ...)`` plus the ``index`` that restores
    the padded layout via :func:`tinyops.unpad`.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(B, S, ...)`` on CPU or CUDA (any dtype;
        rows are copied as raw bytes).
    mask : torch.Tensor
        Contiguous bool tensor of shape ``(B, S)`` on the same device as ``x``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernels on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(packed, index, cu_seqlens)``:

        - ``packed``: ``(N_kept, ...)`` with ``x``'s trailing shape and dtype;
        - ``index``: int64 ``(N_kept,)`` flat row ids ``b * S + s`` in
          row-major order, the inverse map for :func:`tinyops.unpad`;
        - ``cu_seqlens``: int32 ``(B + 1,)`` cumulative valid counts per batch
          row (``[0, len_0, len_0 + len_1, ...]``), ready for
          :func:`tinyops.attention_prefill`.

    Notes
    -----
    ``N_kept`` is data-dependent, so the output shape requires reading the mask
    on the host (one sync for CUDA input, like ``torch.nonzero``); this op is
    therefore not CUDA-Graph capturable.
    """
    return call_with_stream(stream, _ext.get_namespace().pack_rows, x, mask)


def unpad(
    packed: torch.Tensor,
    index: torch.Tensor,
    padded_shape: tuple[int, ...] | list[int],
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Scatter packed rows back into a zero-filled padded tensor.

    Inverse of :func:`tinyops.pack_rows`: for each packed row ``k``, row
    ``index[k]`` of the flattened output is written with ``packed[k]``; all
    other rows stay zero (matching phyai's
    ``new_zeros(...).index_copy_(0, index, packed)``).

    Parameters
    ----------
    packed : torch.Tensor
        Contiguous tensor of shape ``(N, ...)`` on CPU or CUDA (any dtype).
    index : torch.Tensor
        Contiguous int64 tensor of shape ``(N,)`` with flat row ids in
        ``[0, prod(padded_shape))``, same device as ``packed``.
    padded_shape : tuple[int, ...] | list[int]
        Leading dimensions of the output (e.g. ``(B, S)``), non-negative.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``packed``.

    Returns
    -------
    torch.Tensor
        Newly allocated zero-filled tensor of shape
        ``padded_shape + packed.shape[1:]``, same dtype/device as ``packed``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().unpad,
        packed,
        index,
        [int(d) for d in padded_shape],
    )
