"""Axial 2-D vision RoPE cos/sin generation (Qwen3-VL vision tower)."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def vision_rope_cos_sin(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build axial 2-D vision RoPE cos/sin tables from (row, col) positions.

    Qwen3-VL's vision tower encodes each patch with an axial 2-D RoPE: the row
    (height) and col (width) positions each get their own ``inv_freq`` block,
    concatenated and then half-duplicated (rotate-half layout) to ``head_dim``::

        freqs = cat([row_pos * inv_freq, col_pos * inv_freq], dim=-1)  # head_dim / 2
        emb   = cat([freqs, freqs], dim=-1)                            # head_dim
        cos, sin = cos(emb) * scaling, sin(emb) * scaling

    Parameters
    ----------
    position_ids : torch.Tensor
        Contiguous int32 / int64 tensor ``(N, 2)`` on CPU or CUDA; column 0 is
        the row position, column 1 the col position (``N`` = number of patches).
    inv_freq : torch.Tensor
        Contiguous 1-D floating tensor ``(head_dim / 4,)`` on the same device
        as ``position_ids`` (cast to float32 internally), shared by both axes
        (e.g. ``1 / 10000 ** (arange(0, head_dim // 2, 2) / (head_dim // 2))``
        for ``head_dim = 72`` gives 18 frequencies).
    attention_scaling : float
        Scalar multiplied into both cos and sin (default 1.0).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``position_ids``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(cos, sin)``, each ``(N, head_dim)`` float32 on ``position_ids``'
        device (``head_dim = 4 * inv_freq.numel()``). The result feeds directly
        into :func:`tinyops.apply_rope`.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().vision_rope_cos_sin,
        position_ids,
        inv_freq,
        float(attention_scaling),
    )
