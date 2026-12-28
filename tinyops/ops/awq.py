"""AWQ int4 weight format: nibble pack/unpack, quantization and dequantization."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def pack_int4(
    x: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Pack int4 values (stored in int8 / uint8) into AWQ int32 format.

    The last dimension ``K`` must be a multiple of 8; each group of 8
    consecutive values becomes one int32 using AWQ's nibble order: output
    column ``c`` (0..7) lives in nibble ``(c & 1) * 4 + (c >> 1)``. Only the
    low 4 bits of each input value are used.

    Returns an ``int32`` tensor of shape ``x.shape[:-1] + (K // 8,)``.
    """
    return call_with_stream(stream, _ext.get_namespace().pack_int4, x)


def unpack_int4(
    packed: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Unpack AWQ int32 nibbles back to int8 values in ``[0, 15]``.

    Inverse of :func:`pack_int4`: returns an ``int8`` tensor of shape
    ``packed.shape[:-1] + (8 * packed.shape[-1],)`` in the original order.
    """
    return call_with_stream(stream, _ext.get_namespace().unpack_int4, packed)


def quantize_awq_weight(
    w: torch.Tensor,
    group_size: int = 128,
    *,
    symmetric: bool = False,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight ``(N, K)`` into the AWQ int4 format.

    Per group ``g`` (``group_size`` input channels) and output channel ``n``,
    computed in fp32 with the scale rounded to ``w``'s dtype before use::

        asymmetric: scale = max(max - min, 1e-5) / 15
                    zp    = clamp(round(-min / scale), 0, 15)
        symmetric : scale = max(max(|min|, |max|), 1e-8) / 7
                    zp    = 8
        q = clamp(round(w / scale) + zp, 0, 15)

    Parameters
    ----------
    w : torch.Tensor
        Contiguous 2-D ``(N, K)`` tensor (float32 / float16 / bfloat16) on CPU
        or CUDA; ``N % 8 == 0`` and ``K % group_size == 0``.
    group_size : int
        Number of input channels sharing one scale / zero point (default 128).
    symmetric : bool
        Use symmetric quantization (zero point fixed at 8).

    Returns
    -------
    tuple of torch.Tensor
        ``(qweight, scales, qzeros)`` with shapes ``(K, N // 8)`` int32,
        ``(K // group_size, N)`` (``w``'s dtype) and ``(K // group_size, N // 8)``
        int32.
    """
    return call_with_stream(
        stream, _ext.get_namespace().quantize_awq_weight, w, group_size, symmetric
    )


def awq_dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Dequantize AWQ int4 weights: ``out[k, n] = (q[k, n] - zp[k // G, n]) * scale``.

    Parameters
    ----------
    qweight : torch.Tensor
        Contiguous ``int32`` tensor ``(K, N // 8)``.
    scales : torch.Tensor
        Contiguous ``(K // G, N)`` tensor (float32 / float16 / bfloat16) on the
        same device; the group size ``G`` is inferred as ``K // scales.shape[0]``.
    qzeros : torch.Tensor
        Contiguous ``int32`` tensor ``(K // G, N // 8)`` on the same device.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(K, N)`` tensor with ``scales``' dtype.
    """
    return call_with_stream(
        stream, _ext.get_namespace().awq_dequantize, qweight, scales, qzeros
    )


def awq_gemv_cpu(
    x: torch.Tensor,
    qweight_t: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """CPU W4A8 AWQ GEMV over a transposed host-resident weight.

    ``qweight_t`` is the int32 ``(N // 8, K)`` transpose of the GPU AWQ layout
    ``(K, N // 8)`` (AWQ nibble order, zero point 8), so the 8 channels packed
    in one word are contiguous over ``K`` for host-side experts. Computes
    ``y[m, n] = scales[n] * sum_k x[m, k] * (q[n, k] - 8)`` in fp32 and rounds
    once to ``x``'s dtype.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous CPU ``(M, K)`` activation (float32 / float16 / bfloat16).
    qweight_t : torch.Tensor
        Contiguous CPU ``int32`` tensor ``(N // 8, K)``.
    scales : torch.Tensor
        Contiguous CPU ``float32`` per-channel scales ``(N,)``.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(M, N)`` tensor with ``x``'s dtype.
    """
    return call_with_stream(
        None, _ext.get_namespace().awq_gemv_cpu, x, qweight_t, scales
    )


def awq_moe_cpu(
    x: torch.Tensor,
    gate_up_qweight_t: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_qweight_t: torch.Tensor,
    down_scales: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Fused CPU MoE expert over host-resident transposed AWQ weights.

    For every assignment ``a`` (``token_ids[a]``, ``expert_ids[a]``,
    ``weights[a]``) evaluates ``down(silu(gate(x)) * up(x))`` in fp32 and
    accumulates ``weights[a] * expert_out`` into ``out[token_ids[a]]``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous CPU ``(T, hidden)`` activation (float32 / float16 / bfloat16).
    gate_up_qweight_t : torch.Tensor
        Contiguous CPU ``int32`` ``(E, 2 * I // 8, hidden)`` transposed AWQ weights.
    gate_up_scales : torch.Tensor
        Contiguous CPU ``float32`` ``(E, 2 * I)`` per-channel scales.
    down_qweight_t : torch.Tensor
        Contiguous CPU ``int32`` ``(E, hidden // 8, I)`` transposed AWQ weights.
    down_scales : torch.Tensor
        Contiguous CPU ``float32`` ``(E, hidden)`` per-channel scales.
    token_ids : torch.Tensor
        Contiguous CPU 1-D int32/int64 assignment token indices.
    expert_ids : torch.Tensor
        Contiguous CPU 1-D int32/int64 assignment expert indices.
    weights : torch.Tensor
        Contiguous CPU ``float32`` routing weights ``(A,)``.

    Returns
    -------
    torch.Tensor
        Newly allocated float32 ``(T, hidden)`` tensor.
    """
    return call_with_stream(
        None,
        _ext.get_namespace().awq_moe_cpu,
        x,
        gate_up_qweight_t,
        gate_up_scales,
        down_qweight_t,
        down_scales,
        token_ids,
        expert_ids,
        weights,
    )


def awq_moe_cpu_assign(
    x: torch.Tensor,
    gate_up_qweight_t: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_qweight_t: torch.Tensor,
    down_scales: torch.Tensor,
    token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Per-assignment CPU MoE expert outputs over host-resident AWQ weights.

    Evaluates ``down(silu(gate(x)) * up(x))`` for every assignment
    ``(token_ids[a], expert_ids[a])`` with the same W4A8 activation
    quantization, deterministic SiLU and output rounding as the GPU path, and
    returns each assignment's output separately so callers can combine hot
    (GPU) and cold (CPU) experts in a single deterministic reduction.

    Returns
    -------
    torch.Tensor
        Newly allocated float32 ``(A, hidden)`` tensor holding the rounded
        expert outputs (``A = token_ids.numel()``).
    """
    return call_with_stream(
        None,
        _ext.get_namespace().awq_moe_cpu_assign,
        x,
        gate_up_qweight_t,
        gate_up_scales,
        down_qweight_t,
        down_scales,
        token_ids,
        expert_ids,
    )


def awq_moe_hybrid_cpu(
    hot_assign: torch.Tensor,
    x: torch.Tensor,
    gate_up_qweight_t: torch.Tensor,
    gate_up_scales: torch.Tensor,
    down_qweight_t: torch.Tensor,
    down_scales: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    slot_of_id: torch.Tensor,
    hit_counts: torch.Tensor,
) -> torch.Tensor:
    """Fused CPU reduction for hybrid CPU+GPU MoE.

    Combines per-assignment GPU hot-expert outputs with CPU cold-expert outputs
    (evaluated on the host AWQ copies) and reduces the weighted top-k terms in
    slot order. Updates ``hit_counts`` in place for routing rebalancing.
    """
    return call_with_stream(
        None,
        _ext.get_namespace().awq_moe_hybrid_cpu,
        hot_assign,
        x,
        gate_up_qweight_t,
        gate_up_scales,
        down_qweight_t,
        down_scales,
        expert_ids,
        weights,
        slot_of_id,
        hit_counts,
    )
