"""Interleaved 3-D M-RoPE cos/sin generation (Qwen3-VL / Qwen3.5)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .. import _ext
from ._stream import call_with_stream


def mrope_cos_sin(
    position_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: Sequence[int],
    attention_scaling: float = 1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build interleaved M-RoPE cos/sin tables from 3-D position ids.

    ``freqs[axis] = position_ids[axis] * inv_freq`` are woven into
    ``rotary_dim / 2`` frequency slots at stride 3: temporal fills every slot,
    then height (offset 1) and width (offset 2) overwrite their slots up to
    ``mrope_section[1] * 3`` / ``mrope_section[2] * 3``. The frequencies are
    duplicated (rotate-half layout) to ``rotary_dim = 2 * len(inv_freq)``.

    Parameters
    ----------
    position_ids : torch.Tensor
        Contiguous int32 / int64 tensor ``(3, B, S)`` (temporal, height, width)
        or ``(B, S)`` (broadcast across all three axes, plain 1-D RoPE).
    inv_freq : torch.Tensor
        Contiguous 1-D floating tensor ``(rotary_dim / 2,)`` on the same device
        as ``position_ids`` (cast to float32 internally).
    mrope_section : sequence of int
        Three non-negative per-axis slot counts ``(t, h, w)`` summing to
        ``inv_freq.numel()``.
    attention_scaling : float
        Scalar multiplied into both cos and sin (default 1.0).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``position_ids``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(cos, sin)``, each ``(B, S, rotary_dim)`` float32 on ``position_ids``'
        device. The result feeds directly into :func:`tinyops.apply_rope`.
    """
    sections = [int(s) for s in mrope_section]
    return call_with_stream(
        stream,
        _ext.get_namespace().mrope_cos_sin,
        position_ids,
        inv_freq,
        sections,
        float(attention_scaling),
    )
