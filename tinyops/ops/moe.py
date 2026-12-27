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


def moe_fused_gate(
    scores: torch.Tensor,
    topk: int,
    *,
    bias: Optional[torch.Tensor] = None,
    scoring_func: str = "softmax",
    normalize: bool = True,
    routed_scaling_factor: float = 1.0,
    num_expert_group: int = 1,
    topk_group: int = 1,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MoE router gate: scoring + bias + grouped top-k + renorm / scaling.

    For every row (leading dims of ``scores`` flattened):

    - ``activated = softmax(fp32(scores))`` (``"softmax"``), ``sigmoid(fp32(scores))``
      (``"sigmoid"``) or ``sqrt(softplus(fp32(scores)))`` (``"sqrtsoftplus"``);
    - ``rank = activated + bias`` (``bias`` only affects ranking, never the
      selected weight);
    - grouped routing (``num_expert_group > 1``): each group's score is the sum
      of its top-2 ``rank`` values, the ``topk_group`` best groups are kept
      (ties -> lower group id) and experts of dropped groups are excluded;
    - the ``topk`` largest ``rank`` entries are selected (ties -> lower expert
      id) and their weights are ``activated[expert]``; ``normalize`` divides
      them by their sum (sum <= 0 leaves them at 0) and
      ``routed_scaling_factor`` is then multiplied in.

    Parameters
    ----------
    scores : torch.Tensor
        Contiguous ``(..., E)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    topk : int
        Number of selected experts, ``1 <= topk <= E``.
    bias : torch.Tensor, optional
        Contiguous 1-D ``(E,)`` correction bias (float32 / float16 /
        bfloat16), same device as ``scores``.
    scoring_func : str
        ``"softmax"`` (default), ``"sigmoid"`` or ``"sqrtsoftplus"``.
    normalize : bool
        Renormalize the selected weights to sum to 1 (default ``True``).
    routed_scaling_factor : float
        Multiplied into the output weights (default ``1.0``).
    num_expert_group : int
        Number of expert groups (``>= 1``, must divide ``E``; default 1).
    topk_group : int
        Number of kept groups (``1 <= topk_group <= num_expert_group``).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(weights, ids)`` with shape ``scores.shape[:-1] + (topk,)``:
        ``weights`` float32, ``ids`` int32.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().moe_fused_gate,
        scores,
        int(topk),
        bias,
        str(scoring_func),
        bool(normalize),
        float(routed_scaling_factor),
        int(num_expert_group),
        int(topk_group),
    )


def router_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Small-M router logits GEMV: ``y = x @ weight^T`` with float32 output.

    Reads each weight row once for a tile of up to 8 token rows, suited to
    decode-sized MoE routers (``x`` rows <= 64).

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(..., K)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16); leading dims are flattened to ``M``.
    weight : torch.Tensor
        Contiguous ``(N, K)`` tensor, same dtype and device as ``x``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated float32 ``(..., N)`` tensor on ``x``'s device.
    """
    return call_with_stream(stream, _ext.get_namespace().router_gemv, x, weight)


def moe_permute_quant(
    x: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    topk: int,
    *,
    group_size: int = 0,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused expert token permutation + symmetric int8 quantization.

    Gathers token rows into the padded expert order from ``moe_align_block_size``
    and quantizes each gathered row in one pass::

        out[p] = x[sorted_token_ids[p] // topk]   (zeros for padding / negative ids)
        scale = max_abs / 127, q = clamp(round_half_to_even(out / scale), -127, 127)

    With ``group_size == 0`` the scale is per row (``(P,)``); with
    ``group_size > 0`` it is per row per ``group_size`` block (``(P, H/G)``).
    Padding rows and all-zero groups produce ``q = 0`` and ``scale = 0``.

    Parameters
    ----------
    x : torch.Tensor
        Contiguous 2-D ``(T, H)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    sorted_token_ids : torch.Tensor
        Contiguous int32 / int64 1-D ``(P,)`` tensor on the same device.
    topk : int
        Top-k per token (``>= 1``).
    group_size : int
        ``0`` for per-token quantization, otherwise a positive divisor of ``H``.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(q, scale)``: ``q`` int8 ``(P, H)``, ``scale`` float32 ``(P,)`` or
        ``(P, H / group_size)``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().moe_permute_quant,
        x,
        sorted_token_ids,
        int(topk),
        int(group_size),
    )


def grouped_gemm_w4a16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    expert_ids: torch.Tensor,
    block_m: int,
    *,
    bias: Optional[torch.Tensor] = None,
    num_rows: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Grouped AWQ W4A16 expert GEMM over block-aligned rows.

    Block ``b`` (rows ``[b * block_m, (b + 1) * block_m)``) uses expert
    ``e = expert_ids[b]``::

        W_e[n, k] = round_to_x_dtype((q[e, k, n] - zp[e, k/G, n]) * scale[e, k/G, n])
        y[r, n]   = sum_k x[r, k] * W_e[n, k] + bias[e, n]

    The dequantized weight is rounded to ``x``'s dtype (matching AWQ kernels),
    multiplied with ``x`` through Tensor Core ``mma.sync.m16n8k16`` (fp32
    accumulation), bias is added in fp32 and the result is rounded once to
    ``out_dtype``. float16 / bfloat16 activations use the Tensor Core path when
    ``block_m`` is in ``{16, 32, 64}``; float32 activations and other block
    sizes use a naive scalar kernel. Blocks with expert id ``< 0`` or ``>= E``,
    blocks starting at or after ``num_rows`` and rows at/after ``num_rows`` are
    zero-filled (without bias).

    Parameters
    ----------
    x : torch.Tensor
        Contiguous ``(M, K)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    qweight : torch.Tensor
        Contiguous int32 AWQ weights ``(E, K, N/8)`` on the same device.
    scales : torch.Tensor
        Contiguous ``(E, K/G, N)`` per-group scales with ``x``'s dtype.
    qzeros : torch.Tensor
        Contiguous int32 AWQ zero points ``(E, K/G, N/8)``.
    expert_ids : torch.Tensor
        Contiguous int32 / int64 1-D ``(ceil(M / block_m),)`` tensor.
    block_m : int
        Rows per block (must match ``moe_align_block_size``'s ``block_size``).
    bias : torch.Tensor, optional
        Contiguous ``(E, N)`` bias (float32 / float16 / bfloat16).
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
        _ext.get_namespace().grouped_gemm_w4a16,
        x,
        qweight,
        scales,
        qzeros,
        expert_ids,
        int(block_m),
        bias,
        num_rows,
        out_dtype,
    )


def fused_experts(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    block_m: int = 64,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Fused MoE experts forward (permute + gate_up + silu_and_mul + down + sum).

    Computes, for every token ``t`` and top-k slot ``j`` (expert ``e =
    topk_ids[t, j]``, weight ``w = topk_weights[t, j]``)::

        gate_up = round(x[t] @ w13[e]^T)            # first I = gate, next I = up
        act     = round(round(silu(gate)) * up)
        down    = round(act @ w2[e]^T)
        out[t]  = round(sum_j w * down)

    matching the composed pipeline
    ``moe_align_block_size -> moe_permute -> grouped_gemm -> silu_and_mul ->
    grouped_gemm -> moe_sum_reduce`` while fusing the gather into the gate_up
    kernel and the weighted scatter into the down kernel epilogue. CUDA uses a
    tiled fp32-accumulating SIMT kernel for ``block_m`` in ``{8, 16, 32, 64}``
    and a per-row fallback otherwise; accumulation order of the final weighted
    sum is unspecified (fp32 atomics).

    Parameters
    ----------
    hidden : torch.Tensor
        Contiguous ``(T, H)`` tensor on CPU or CUDA (float32 / float16 /
        bfloat16).
    w13 : torch.Tensor
        Contiguous ``(E, 2 * I, H)`` tensor, same dtype and device as
        ``hidden``; first ``I`` rows are the gate projection, next ``I`` rows
        the up projection.
    w2 : torch.Tensor
        Contiguous ``(E, H, I)`` tensor, same dtype and device as ``hidden``.
    topk_weights : torch.Tensor
        Contiguous float32 ``(T, K)`` router weights.
    topk_ids : torch.Tensor
        Contiguous int32 / int64 ``(T, K)`` expert ids in ``[0, E)`` (checked on
        CPU; CUDA does not bounds-check).
    block_m : int
        Rows per grouped-GEMM block (``>= 1``, default 64).
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        Newly allocated ``(T, H)`` tensor with ``hidden``'s dtype and device.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().fused_experts,
        hidden,
        w13,
        w2,
        topk_weights,
        topk_ids,
        int(block_m),
    )
