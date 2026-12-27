"""Mixture-of-Experts operators (Qwen4-35B-A3B / Qwen2Moe / Qwen3-MoE).

Routing, expert block alignment, token permutation, grouped expert GEMM,
weighted reduction and the shared-expert sigmoid gate.
"""
from __future__ import annotations

from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def topk_softmax(
    logits: torch.Tensor,
    k: int,
    *,
    normalize: bool = True,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MoE router: softmax over all experts followed by top-k selection.

    For every row (leading dims of ``logits`` flattened):

    ``w = softmax(fp32(logits))`` over the expert dimension, then the ``k``
    largest entries are selected (ties broken by the lower expert index) and,
    when ``normalize`` is true, divided by their sum (``norm_topk_prob``).

    Parameters
    ----------
    logits : torch.Tensor
        Contiguous ``(..., E)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    k : int
        Number of selected experts, ``1 <= k <= E``.
    normalize : bool
        Renormalize the selected weights to sum to 1 (default ``True``).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(weights, ids)`` with shape ``logits.shape[:-1] + (k,)``: ``weights``
        is float32, ``ids`` is int32.
    """
    return call_with_stream(
        stream, _ext.get_namespace().topk_softmax, logits, int(k), bool(normalize)
    )


def shared_expert_gate(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Shared-expert sigmoid gate: ``y = out * sigmoid(x @ weight)``.

    Matches ``F.sigmoid(shared_expert_gate(hidden_states)) * shared_expert_output``
    in ``Qwen2MoeSparseMoeBlock``: the dot product and sigmoid run in fp32 and
    the product is rounded once to ``out.dtype``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(..., H)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    weight : torch.Tensor
        Contiguous 1-D ``(H,)`` tensor, same dtype and device as ``x``.
    out : torch.Tensor
        Contiguous tensor with the same shape, dtype and device as ``x`` (the
        shared expert's output).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated tensor with ``out``'s shape, dtype and device.
    """
    return call_with_stream(stream, _ext.get_namespace().shared_expert_gate, x, weight, out)


def moe_align_block_size(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int = 16,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group top-k expert assignments by expert and pad each group to blocks.

    Flat assignment id ``i`` corresponds to ``token = i // k, slot = i % k``.
    Every expert's count is padded up to a multiple of ``block_size`` so each
    block of a grouped GEMM belongs to a single expert (vLLM / flashinfer
    layout).

    Parameters
    ----------
    topk_ids : torch.Tensor
        Contiguous int32 / int64 tensor of any shape (typically ``(T, k)``) on
        CPU or CUDA, values in ``[0, num_experts)``. Out-of-range ids raise on
        CPU; CUDA does not bounds-check (no host sync).
    num_experts : int
        Number of experts (``>= 1``; CUDA shared memory supports up to 4095).
    block_size : int
        Rows per grouped-GEMM block (``>= 1``, default 16).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(sorted_token_ids, expert_ids, num_tokens_post_pad)``:

        - ``sorted_token_ids`` int32 ``(max_blocks * block_size,)``: flat
          assignment ids grouped by expert, padding slots hold the sentinel
          ``topk_ids.numel()`` (order within an expert is unspecified);
        - ``expert_ids`` int32 ``(max_blocks,)``: expert index per block, ``-1``
          for blocks past ``num_tokens_post_pad``;
        - ``num_tokens_post_pad`` int32 ``(1,)``: number of padded rows used.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().moe_align_block_size,
        topk_ids,
        int(num_experts),
        int(block_size),
    )


def moe_permute(
    x: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    topk: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Gather token rows into the padded expert order from ``moe_align_block_size``.

    ``out[p] = x[sorted_token_ids[p] // topk]`` for valid ids
    (``< num_tokens * topk``); padding sentinels produce zero rows. Rows are
    copied as raw bytes, so any dtype is supported.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(T, ...)`` tensor on CPU or CUDA.
    sorted_token_ids : torch.Tensor
        Contiguous int32 / int64 1-D tensor ``(P,)`` on the same device.
    topk : int
        Top-k per token (``>= 1``).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(P, ...)`` tensor with ``x``'s trailing shape, dtype
        and device.
    """
    return call_with_stream(
        stream, _ext.get_namespace().moe_permute, x, sorted_token_ids, int(topk)
    )


def grouped_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    expert_ids: torch.Tensor,
    block_m: int,
    *,
    bias: Optional[torch.Tensor] = None,
    num_rows: Optional[torch.Tensor] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Grouped expert GEMM over block-aligned rows.

    Block ``b`` (rows ``[b * block_m, (b + 1) * block_m)``) uses expert
    ``expert_ids[b]``::

        y[r, n] = sum_k x[r, k] * weight[e, n, k] + bias[e, n]

    accumulated in fp32 with a single rounding. Blocks with expert id ``< 0``
    or ``>= E`` are zero-filled (without bias).

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(M, K)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    weight : torch.Tensor
        Contiguous ``(E, N, K)`` tensor, same dtype and device as ``x``.
    expert_ids : torch.Tensor
        Contiguous int32 / int64 1-D tensor ``(ceil(M / block_m),)`` on the
        same device.
    block_m : int
        Rows per block; must match ``moe_align_block_size``'s ``block_size``.
        ``block_m`` in ``{8, 16, 32, 64}`` uses a shared-memory tiled CUDA
        kernel; other sizes fall back to a per-row kernel.
    bias : torch.Tensor, optional
        Contiguous ``(E, N)`` bias, same dtype and device as ``x``.
    num_rows : torch.Tensor, optional
        Scalar int32 / int64 tensor on the same device, typically
        ``moe_align_block_size``'s ``num_tokens_post_pad``: blocks starting at
        or after this row count are skipped and rows at/after it are
        zero-filled. Read on device, so decode skips padding blocks without a
        host sync.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(M, N)`` tensor with ``x``'s dtype and device.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().grouped_gemm,
        x,
        weight,
        expert_ids,
        int(block_m),
        bias,
        num_rows,
    )


def moe_sum_reduce(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    topk: int,
    num_tokens: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Weighted unpermute-sum of expert outputs back to token order.

    ``out[t] = sum over padded rows p (id = sorted_token_ids[p]) mapping to
    token t of topk_weights[t, id % topk] * x[p]``, accumulated in fp32 with a
    single rounding; padding sentinels (``id < 0`` or
    ``id >= num_tokens * topk``) are skipped. CUDA accumulates with fp32 atomics
    into a temporary buffer, so summation order is unspecified.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(P, H)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    topk_weights : torch.Tensor
        Contiguous float32 ``(num_tokens, topk)`` tensor on the same device.
    sorted_token_ids : torch.Tensor
        Contiguous int32 / int64 1-D tensor ``(P,)`` on the same device.
    topk : int
        Top-k per token.
    num_tokens : int
        Number of output tokens ``T``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(num_tokens, H)`` tensor with ``x``'s dtype and
        device.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().moe_sum_reduce,
        x,
        topk_weights,
        sorted_token_ids,
        int(topk),
        int(num_tokens),
    )


def moe_topk_sum(
    x: torch.Tensor,
    weights: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Weighted sum over the top-k dimension: ``out[..., h] = sum_j w[..., j] * x[..., j, h]``.

    Accumulated in fp32 with a single rounding.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(..., topk, H)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    weights : torch.Tensor
        Contiguous float32 tensor with shape ``x.shape[:-1]`` on the same
        device.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(..., H)`` tensor with ``x``'s dtype and device.
    """
    return call_with_stream(stream, _ext.get_namespace().moe_topk_sum, x, weights)


def grouped_gemm_w8a8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    expert_ids: torch.Tensor,
    block_m: int,
    *,
    bias: Optional[torch.Tensor] = None,
    num_rows: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Quantized W8A8 grouped expert GEMM over block-aligned rows.

    Block ``b`` (rows ``[b * block_m, (b + 1) * block_m)``) uses expert
    ``e = expert_ids[b]``::

        y[r, n] = fp32(sum_k x_q[r, k] * w_q[e, n, k])
                  * (x_scale[r] * w_scale[e, n]) + bias[e, n]

    The int8 dot products accumulate exactly in int32 (Tensor Core
    ``mma.sync.m16n8k32`` when ``block_m`` is in ``{16, 32, 64}``, ``K % 32 ==
    0`` and the tensors are 16-byte aligned; otherwise a naive int32 kernel),
    then the accumulator is converted to fp32 once, scaled and bias-added in
    fp32 with a single rounding to ``out_dtype``. Blocks with expert id ``< 0``
    or ``>= E``, blocks starting at or after ``num_rows`` and rows at/after
    ``num_rows`` are zero-filled (without bias).

    Parameters
    ----------
    x_q : torch.Tensor
        Contiguous int8 activation ``(M, K)`` on CPU or CUDA.
    x_scale : torch.Tensor
        Contiguous float32 per-token scale ``(M,)`` (see
        :func:`tinyops.quantize_per_token`).
    w_q : torch.Tensor
        Contiguous int8 weight ``(E, N, K)`` on the same device (see
        :func:`tinyops.quantize_per_channel` per expert).
    w_scale : torch.Tensor
        Contiguous float32 per-expert per-channel scale ``(E, N)``.
    expert_ids : torch.Tensor
        Contiguous int32 / int64 1-D tensor ``(ceil(M / block_m),)`` on the same
        device (see :func:`tinyops.moe_align_block_size`).
    block_m : int
        Rows per block (must match ``moe_align_block_size``'s ``block_size``).
        ``block_m`` in ``{16, 32, 64}`` with ``K % 32 == 0`` uses the int8
        Tensor Core kernel; other shapes fall back to a naive int32 kernel.
    bias : torch.Tensor, optional
        Contiguous ``(E, N)`` bias (float32 / float16 / bfloat16), same device.
    num_rows : torch.Tensor, optional
        Scalar int32 / int64 tensor on the same device, typically
        ``moe_align_block_size``'s ``num_tokens_post_pad``: blocks starting at
        or after this row count are skipped and rows at/after it are
        zero-filled. Read on device, so decode avoids padding-block work
        without a host sync.
    out_dtype : torch.dtype, optional
        Output dtype: float32 (default), float16 or bfloat16.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(M, N)`` tensor with ``out_dtype``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().grouped_gemm_w8a8,
        x_q,
        x_scale,
        w_q,
        w_scale,
        expert_ids,
        int(block_m),
        bias,
        num_rows,
        out_dtype,
    )


def grouped_gemm_w4a8(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    qweight: torch.Tensor,
    w_scales: torch.Tensor,
    w_qzeros: torch.Tensor,
    expert_ids: torch.Tensor,
    block_m: int,
    *,
    bias: Optional[torch.Tensor] = None,
    num_rows: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Quantized AWQ W4A8 grouped expert GEMM over block-aligned rows.

    Block ``b`` (rows ``[b * block_m, (b + 1) * block_m)``) uses expert
    ``e = expert_ids[b]``::

        y[r, n] = sum_g (sum_{k in g} x_q[r, k] * (q[e, k, n] - zp[e, g, n]))
                      * w_scales[e, g, n] * x_scale[r or (r, g)]  + bias[e, n]

    The AWQ int4 weight is unpacked to int8 ``q - zp`` (exact, in [-15, 15])
    and multiplied with int8 activations using int8 Tensor Cores with exact
    int32 accumulation per k-tile; at each group boundary the int32
    accumulator is converted to fp32 and scaled by ``w_scales[e, g, n] *
    x_scale``. ``bias`` is added in fp32 and the result is rounded once to
    ``out_dtype``. The Tensor Core path requires ``block_m`` in ``{16, 32, 64}``
    and ``group_size % 32 == 0``; other shapes use a naive scalar kernel.
    Blocks with expert id ``< 0`` or ``>= E``, blocks starting at or after
    ``num_rows`` and rows at/after ``num_rows`` are zero-filled (without bias).

    Parameters
    ----------
    x_q : torch.Tensor
        Contiguous int8 activation ``(M, K)`` on CPU or CUDA.
    x_scale : torch.Tensor
        Contiguous float32 activation scale: ``(M,)`` per-token or
        ``(M, K // G)`` per-token per-group.
    qweight : torch.Tensor
        AWQ int4 weights ``int32 (E, K, N // 8)`` (see
        :func:`tinyops.quantize_awq_weight` per expert).
    w_scales : torch.Tensor
        Contiguous float32 per-group weight scales ``(E, K // G, N)``; ``G`` is
        inferred as ``K // w_scales.shape[1]``.
    w_qzeros : torch.Tensor
        AWQ zero points ``int32 (E, K // G, N // 8)``.
    expert_ids : torch.Tensor
        Contiguous int32 / int64 1-D tensor ``(ceil(M / block_m),)`` on the same
        device.
    block_m : int
        Rows per block (must match ``moe_align_block_size``'s ``block_size``).
        ``block_m`` in ``{16, 32, 64}`` with ``group_size % 32 == 0`` uses the
        int8 Tensor Core kernel; other shapes fall back to a naive kernel.
    bias : torch.Tensor, optional
        Contiguous ``(E, N)`` bias (float32 / float16 / bfloat16), same device.
    num_rows : torch.Tensor, optional
        Scalar int32 / int64 tensor on the same device, typically
        ``moe_align_block_size``'s ``num_tokens_post_pad``, read on device.
    out_dtype : torch.dtype, optional
        Output dtype: float32 (default), float16 or bfloat16.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(M, N)`` tensor with ``out_dtype``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().grouped_gemm_w4a8,
        x_q,
        x_scale,
        qweight,
        w_scales,
        w_qzeros,
        expert_ids,
        int(block_m),
        bias,
        num_rows,
        out_dtype,
    )
