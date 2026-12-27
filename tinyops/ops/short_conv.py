"""Qwen4 PLE short-convolution helpers with a sliding state pool."""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream

_ACTIVATIONS = ("silu", "gelu", "gelu_tanh")


def _check_activation(op_name: str, activation: str) -> None:
    if activation not in _ACTIVATIONS:
        raise RuntimeError(
            f"tinyops.{op_name}: unsupported activation '{activation}' "
            "(expected 'silu', 'gelu' or 'gelu_tanh')"
        )


def short_conv_state(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Build ``[selected state, x]`` and advance real decode slots in place.

    Matches sglang's ``fused_qwen4_short_conv_state``::

        conv_input[b, c, :state_len] = state[slot, c, :]
        conv_input[b, c, state_len]  = x[b, c]
        state[slot, c, :-1]          = state[slot, c, 1:]   # slot != 0 only
        state[slot, c, -1]           = x[b, c]

    Slot 0 is reserved for CUDA-graph padding rows and is never written.

    Parameters
    ----------
    state : torch.Tensor
        Contiguous ``(num_slots, channels, state_len)`` tensor on CPU or CUDA
        (float32, float16 or bfloat16) with ``1 <= state_len <= 16``. Updated
        in place.
    state_indices : torch.Tensor
        Contiguous int32/int64 ``(batch,)`` state pool indices on the same
        device as ``state``.
    x : torch.Tensor
        Contiguous ``(batch, channels)`` tensor with the same dtype and device
        as ``state``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated contiguous ``(batch, channels, state_len + 1)``
        tensor with the same dtype and device as ``state``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().short_conv_state, state, state_indices, x
    )


def short_conv_varlen(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    req_indices: torch.Tensor,
    token_offsets: torch.Tensor,
    dilation: int,
    *,
    activation: str = "silu",
    track_indices: Optional[torch.Tensor] = None,
    track_offsets: Optional[torch.Tensor] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Packed varlen dilated depthwise causal conv with state pool writeback.

    Matches sglang's ``fused_qwen4_varlen_conv`` plus the ``F.silu`` applied by
    Qwen4 PLE (the activation is fused here; the conv result is rounded to
    ``x``'s dtype before the activation, matching ``silu(conv.to(dtype))``)::

        out[t, c] = act( sum_{j=0}^{K-1} weight[c, 0, j] *
                         history(req, off - (K - 1 - j) * dilation, c) )
        history(req, col, c) = state[state_indices[req], c, state_len + col]  # col < 0
                             = x[query_start_loc[req] + col, c]               # col >= 0

    After the convolution, for every non-empty request with a nonzero slot::

        state[slot, c, :] = last state_len inputs of [old state, x[seq]]

    ``track_indices`` / ``track_offsets`` optionally write the same windows (at
    ``track_offsets[req]``) into radix state slots, reusing the old state of the
    request's main slot.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(tokens, channels)`` tensor on CPU or CUDA (float32,
        float16 or bfloat16).
    weight : torch.Tensor
        Contiguous depthwise weight ``(channels, 1, kernel)``, same dtype and
        device as ``x``.
    state : torch.Tensor
        Contiguous ``(num_slots, channels, state_len)`` state pool with
        ``state_len == (kernel - 1) * dilation`` in ``[1, 16]`` and dtype equal
        to ``x``'s dtype or float32. Main and track slots are updated in place.
    state_indices : torch.Tensor
        Contiguous int32/int64 ``(requests,)`` main state slot per request.
    query_start_loc : torch.Tensor
        Contiguous int32/int64 ``(requests + 1,)`` cumulative token offsets
        (0, non-decreasing, last == tokens; value-validated on CPU only).
    req_indices : torch.Tensor
        Contiguous int32/int64 ``(tokens,)`` request index per token.
    token_offsets : torch.Tensor
        Contiguous int32/int64 ``(tokens,)`` token position inside its request.
    dilation : int
        Convolution dilation (>= 1).
    activation : str
        Activation fused after the convolution: ``"silu"`` (default),
        ``"gelu"`` or ``"gelu_tanh"``.
    track_indices, track_offsets : torch.Tensor, optional
        Contiguous int32/int64 ``(requests,)`` radix slot indices and token
        offsets; must be provided together.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernels on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated contiguous ``(tokens, channels)`` tensor with the
        same dtype and device as ``x``.
    """
    _check_activation("short_conv_varlen", activation)
    return call_with_stream(
        stream,
        _ext.get_namespace().short_conv_varlen,
        x,
        weight,
        state,
        state_indices,
        query_start_loc,
        req_indices,
        token_offsets,
        int(dilation),
        activation,
        track_indices,
        track_offsets,
    )


def short_conv_verify(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    valid: torch.Tensor,
    width: int,
    dilation: int,
    *,
    activation: str = "silu",
    intermediate: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """MTP draft verification conv with optional intermediate state windows.

    Matches sglang's ``fused_qwen4_verify_conv`` (with the activation applied in
    the fused epilogue; ``"silu"`` reproduces the sglang bf16 rounding
    boundaries)::

        conv[r, c, s] = sum_{j=0}^{K-1} weight[c, 0, j] *
                        history(r, s + j * dilation, c)      # history = [state, x]
        out[r * width + s, c] = valid ? act(round(conv)) + residual : 0

    When ``intermediate`` is provided, for every request ``r`` and step ``s``
    the state window after consuming step ``s`` is written (zeroed when invalid)::

        intermediate[cache_row, s, c, k] = history(r, s + 1 + k, c)  # k in [0, state_len)

    The main state is not modified.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(requests * width, channels)`` tensor on CPU or CUDA
        (float32, float16 or bfloat16).
    residual : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``x``.
    weight : torch.Tensor
        Contiguous depthwise weight ``(channels, 1, kernel)``, same dtype and
        device as ``x``.
    state : torch.Tensor
        Contiguous ``(num_slots, channels, state_len)`` state pool with
        ``state_len == (kernel - 1) * dilation`` in ``[0, 16]`` and dtype equal
        to ``x``'s dtype or float32. Read only.
    state_indices : torch.Tensor
        Contiguous int32/int64 ``(requests,)`` state slot per request.
    valid : torch.Tensor
        Contiguous bool ``(requests * width,)`` mask; invalid tokens output 0.
    width : int
        Draft width per request (``1 <= width <= 32``); ``x.size(0)`` must
        equal ``requests * width``.
    dilation : int
        Convolution dilation (>= 1).
    activation : str
        Activation applied to the rounded conv result: ``"silu"`` (default),
        ``"gelu"`` or ``"gelu_tanh"``.
    intermediate : torch.Tensor, optional
        Contiguous ``(rows, cache_width, channels, state_len)`` cache with
        ``rows >= requests`` and ``cache_width >= width``, dtype equal to ``x``'s
        dtype or float32. Written in place for steps ``< width``.
    intermediate_state_indices : torch.Tensor, optional
        Contiguous int32/int64 ``(requests,)`` cache row per request (requires
        ``intermediate``); defaults to request index ``r``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernels on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    torch.Tensor
        A newly allocated contiguous ``(requests * width, channels)`` tensor
        with the same dtype and device as ``x``.
    """
    _check_activation("short_conv_verify", activation)
    return call_with_stream(
        stream,
        _ext.get_namespace().short_conv_verify,
        x,
        residual,
        weight,
        state,
        state_indices,
        valid,
        int(width),
        int(dilation),
        activation,
        intermediate,
        intermediate_state_indices,
    )
