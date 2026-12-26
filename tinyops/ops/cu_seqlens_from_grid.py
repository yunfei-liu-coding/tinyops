"""Per-frame cu_seqlens for packed vision patches from a (t, h, w) grid."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def cu_seqlens_from_grid(
    grid_thw: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Build per-frame ``cu_seqlens`` from a vision patch grid.

    Qwen3-VL flattens every image / video frame into one ragged sequence of
    patches and runs block-diagonal (per-frame) attention. Each image ``i``
    has ``(t_i, h_i, w_i)`` in patch units: ``t_i`` frames of ``h_i * w_i``
    patches each. This returns the cumulative frame boundaries consumed by
    :func:`tinyops.attention_prefill` (``cu_seqlens_q=cu, cu_seqlens_k=cu``),
    matching phyai ``get_vision_cu_seqlens``.

    Parameters
    ----------
    grid_thw : torch.Tensor
        Contiguous int32 / int64 tensor ``(num_images, 3)`` of ``(t, h, w)``
        entries on CPU or CUDA; all entries must be non-negative.
    stream : torch.cuda.Stream, optional
        CUDA stream used for the host-to-device transfer; ``None`` (default)
        uses the current stream.

    Returns
    -------
    torch.Tensor
        Newly allocated int32 tensor ``(num_frames + 1,)`` on ``grid_thw``'s
        device, ``num_frames = sum(t)``, with ``cu[0] = 0`` and
        ``cu[f + 1] - cu[f] = h_i * w_i`` for frame ``f`` of image ``i``.

    Notes
    -----
    The output length depends on ``grid_thw`` data, so the tiny grid is read on
    the host (one sync for CUDA input).
    """
    return call_with_stream(stream, _ext.get_namespace().cu_seqlens_from_grid, grid_thw)
