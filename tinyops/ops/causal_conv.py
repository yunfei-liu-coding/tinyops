"""Depthwise causal Conv1d + activation + 3-way split (Qwen3.5 GDN pre-conv)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .. import _ext
from ._stream import call_with_stream

_ACTIVATIONS = ("silu", "gelu", "gelu_tanh")


def causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    split_sizes: Sequence[int],
    activation: str = "silu",
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply a causal depthwise Conv1d to token-major ``x`` and split the result.

    Computes, for ``t >= 0`` and out-of-range positions treated as zero::

        out[b, t, c] = act(sum_{l=0}^{K-1} weight[c, 0, K-1-l] * x[b, t-l, c])

    which is equivalent to ``F.conv1d(x.transpose(1, 2), weight, padding=K-1,
    groups=C)[:, :, :S].transpose(1, 2)`` followed by ``act``. The last
    dimension is split into 3 contiguous tensors of widths ``split_sizes``
    (``(key_dim, key_dim, value_dim)`` for Qwen3.5's GatedDeltaNet).

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(batch, seq, channels)`` on CPU or CUDA
        with dtype float32, float16 or bfloat16.
    weight : torch.Tensor
        Contiguous depthwise weight of shape ``(channels, 1, kernel)``, same
        dtype and device as ``x``.
    split_sizes : sequence of int
        Three non-negative widths summing to ``channels``.
    activation : str
        Activation applied after the convolution: ``"silu"``, ``"gelu"`` or
        ``"gelu_tanh"``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Three newly allocated contiguous tensors of shapes
        ``(batch, seq, split_sizes[i])`` with the same dtype and device as ``x``.
    """
    if len(split_sizes) != 3:
        raise RuntimeError(
            f"tinyops.causal_conv: split_sizes must have 3 entries, got {len(split_sizes)}"
        )
    if activation not in _ACTIVATIONS:
        raise RuntimeError(
            f"tinyops.causal_conv: unsupported activation '{activation}' "
            "(expected 'silu', 'gelu' or 'gelu_tanh')"
        )
    return tuple(
        call_with_stream(
            stream, _ext.get_namespace().causal_conv, x, weight, list(split_sizes), activation
        )
    )
