"""Depthwise causal Conv1d + activation + 3-way split (Qwen3.5 GDN pre-conv)."""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .. import _ext
from ._stream import call_with_stream

_ACTIVATIONS = ("silu", "gelu", "gelu_tanh")


def _check_split_and_activation(op_name: str, split_sizes: Sequence[int], activation: str) -> None:
    if len(split_sizes) != 3:
        raise RuntimeError(
            f"tinyops.{op_name}: split_sizes must have 3 entries, got {len(split_sizes)}"
        )
    if activation not in _ACTIVATIONS:
        raise RuntimeError(
            f"tinyops.{op_name}: unsupported activation '{activation}' "
            "(expected 'silu', 'gelu' or 'gelu_tanh')"
        )


def causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    split_sizes: Sequence[int],
    activation: str = "silu",
    *,
    dilation: int = 1,
    cu_seqlens: Optional[torch.Tensor] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply a causal depthwise Conv1d to token-major ``x`` and split the result.

    Computes, for ``t >= 0`` and out-of-range positions treated as zero::

        out[b, t, c] = act(sum_{l=0}^{K-1} weight[c, 0, K-1-l] * x[b, t-l*dilation, c])

    which is equivalent to ``F.conv1d(x.transpose(1, 2), weight, padding=(K-1)*dilation,
    dilation=dilation, groups=C)[:, :, :S].transpose(1, 2)`` followed by ``act``. The
    last dimension is split into 3 contiguous tensors of widths ``split_sizes``
    (``(key_dim, key_dim, value_dim)`` for Qwen3.5's GatedDeltaNet).

    Two input layouts are supported:

    - padded prefill (default): ``x`` is ``(batch, seq, channels)``; returns three
      ``(batch, seq, split_sizes[i])`` tensors.
    - ragged prefill (``cu_seqlens`` given): ``x`` is ``(total_tokens, channels)``
      and ``cu_seqlens`` is ``(batch + 1,)`` int32/int64 cumulative token offsets.
      The convolution history resets at every sequence boundary; returns three
      ``(total_tokens, split_sizes[i])`` tensors. ``cu_seqlens[0]`` must be 0,
      non-decreasing, and ``cu_seqlens[-1]`` must equal ``total_tokens``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous tensor of shape ``(batch, seq, channels)`` or ragged
        ``(total_tokens, channels)`` on CPU or CUDA with dtype float32, float16
        or bfloat16.
    weight : torch.Tensor
        Contiguous depthwise weight of shape ``(channels, 1, kernel)``, same
        dtype and device as ``x``.
    split_sizes : sequence of int
        Three non-negative widths summing to ``channels``.
    activation : str
        Activation applied after the convolution: ``"silu"``, ``"gelu"`` or
        ``"gelu_tanh"``.
    dilation : int
        Convolution dilation (>= 1, default 1). Qwen4 PLE short conv uses
        ``kernel=4, dilation=3``.
    cu_seqlens : torch.Tensor, optional
        Ragged int32/int64 ``(batch + 1,)`` cumulative token offsets on the same
        device as ``x``. When provided ``x`` must be 2-D ``(total_tokens, channels)``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Three newly allocated contiguous tensors of shapes
        ``(batch, seq, split_sizes[i])`` or ``(total_tokens, split_sizes[i])``
        with the same dtype and device as ``x``.
    """
    _check_split_and_activation("causal_conv", split_sizes, activation)
    return tuple(
        call_with_stream(
            stream,
            _ext.get_namespace().causal_conv,
            x,
            weight,
            list(split_sizes),
            activation,
            cu_seqlens,
            int(dilation),
        )
    )


def causal_conv_decode(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    split_sizes: Sequence[int],
    activation: str = "silu",
    *,
    dilation: int = 1,
    state_indices: Optional[torch.Tensor] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Incremental single-token causal Conv1d decode with an in-place conv state.

    For each batch row ``b`` (state slot ``s = state_indices[b]`` or ``b``)::

        out[b, c] = act(sum_{j=0}^{K-2} weight[c, 0, j] * conv_state[s, c, j*dilation]
                        + weight[c, 0, K-1] * x[b, c])
        conv_state[s, c, 0..L-2] = conv_state[s, c, 1..L-1]
        conv_state[s, c, L-1]    = x[b, c]        # L = (K - 1) * dilation

    ``conv_state`` holds the last ``L`` inputs per channel in chronological
    order (oldest first), so feeding a sequence token by token from a zero state
    reproduces the full :func:`causal_conv` prefill output. The last dimension is
    split into 3 contiguous tensors of widths ``split_sizes``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous single-token input of shape ``(batch, channels)`` or
        ``(batch, 1, channels)`` on CPU or CUDA with dtype float32, float16 or
        bfloat16.
    conv_state : torch.Tensor
        Contiguous ``(num_slots, channels, (kernel - 1) * dilation)`` tensor,
        same dtype and device as ``x``. Updated in place with the new history.
    weight : torch.Tensor
        Contiguous depthwise weight of shape ``(channels, 1, kernel)``, same
        dtype and device as ``x``.
    split_sizes : sequence of int
        Three non-negative widths summing to ``channels``.
    activation : str
        Activation applied after the convolution: ``"silu"``, ``"gelu"`` or
        ``"gelu_tanh"``.
    dilation : int
        Convolution dilation (>= 1, default 1). Qwen4 PLE short conv uses
        ``kernel=4, dilation=3`` (state length 9).
    state_indices : torch.Tensor, optional
        Int32/int64 ``(batch,)`` state pool indices on the same device as ``x``
        (values in ``[0, num_slots)``). When omitted, batch row ``b`` uses slot
        ``b`` and ``conv_state.size(0) >= batch`` is required. Device-side
        indices keep the op CUDA Graph compatible.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``x``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        Three newly allocated contiguous tensors of shapes ``(batch, split_sizes[i])``
        (or ``(batch, 1, split_sizes[i])`` when ``x`` is 3-D) with the same dtype
        and device as ``x``.
    """
    _check_split_and_activation("causal_conv_decode", split_sizes, activation)
    return tuple(
        call_with_stream(
            stream,
            _ext.get_namespace().causal_conv_decode,
            x,
            conv_state,
            weight,
            list(split_sizes),
            activation,
            state_indices,
            int(dilation),
        )
    )
