"""Qwen4 QSA (Qwen Sparse Attention) indexer, sparse attention and FP4 KV ops."""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .. import _ext
from ._stream import call_with_stream


def qsa_index_q_norm_rope_store(
    qk: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    cache_loc: torch.Tensor,
    key_state_buffer: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    num_q_heads: int,
    rotary_dim: int,
    eps: float = 1e-6,
    is_neox_style: bool = True,
    q_heads_padded: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Fused indexer Q prep: GemmaRMSNorm + M-RoPE + raw-K/position store.

    Mirrors sglang ``qsa_index_q_norm_rope_store``. ``qk`` holds
    ``(tokens, (num_q_heads + 1) * head_dim)``; the first ``num_q_heads`` head
    rows are Gemma-normalized (``x * rsqrt(mean(x^2) + eps) * (1 + weight)``),
    rotated with per-axis M-RoPE (NeoX rotate-half or GPT-J), and stored to the
    returned ``(tokens, q_heads_padded, head_dim)`` tensor (padded heads are
    zero-filled). The last head row is copied verbatim into
    ``key_state_buffer[cache_loc]`` and its 3-axis position is written into
    ``rope_position_buffer[cache_loc]``. Intermediate results are rounded to
    ``qk``'s dtype at every boundary of the sglang kernel.

    Parameters
    ----------
    qk, positions, cos_sin_cache, axis_map, weight, cache_loc,
    key_state_buffer, rope_position_buffer
        See ``csrc/include/tinyops/ops.h``. ``out_dtype`` may be ``None``
        (match ``qk``) or ``torch.float8_e4m3fn``.
    num_q_heads, rotary_dim, eps, is_neox_style, q_heads_padded
        Indexer head count, rotated width, RMSNorm epsilon, RoPE pairing style
        and padded output head count.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on.

    Returns
    -------
    torch.Tensor
        ``(tokens, q_heads_padded, head_dim)`` normalized and rotated Q.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().qsa_index_q_norm_rope_store,
        qk,
        positions,
        cos_sin_cache,
        axis_map,
        weight,
        cache_loc,
        key_state_buffer,
        rope_position_buffer,
        num_q_heads,
        rotary_dim,
        eps,
        is_neox_style,
        q_heads_padded,
        out_dtype,
    )


def qsa_index_k_compress_store(
    key_state_buffer: torch.Tensor,
    group_locs: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    write_locs: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    compress_ratio: int,
    rotary_dim: int,
    eps: float = 1e-6,
    is_neox_style: bool = True,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Fused compressed-K prep: group mean + GemmaRMSNorm + M-RoPE + store.

    Mirrors sglang ``qsa_index_k_compress_store``. Each ``compress_ratio``-slot
    group in ``group_locs`` is averaged in fp32 (rounded to the state dtype),
    Gemma-normalized, rotated at the group start slot's stored position, and
    written into ``compressed_k_buffer[write_locs]`` in place. The compressed
    buffer may be float8_e4m3fn.
    """
    call_with_stream(
        stream,
        _ext.get_namespace().qsa_index_k_compress_store,
        key_state_buffer,
        group_locs,
        rope_position_buffer,
        cos_sin_cache,
        axis_map,
        weight,
        write_locs,
        compressed_k_buffer,
        compress_ratio,
        rotary_dim,
        eps,
        is_neox_style,
    )


def qsa_mqa_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: float = -1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """QSA MQA indexer logits over packed variable-length rows.

    ``logits[r, n] = sum_h relu(q[r, h] . k[n, 0]) / score_scale`` for
    ``row_starts[r] <= n < row_ends[r]`` and ``-inf`` elsewhere. ``score_scale
    <= 0`` selects ``1 / sqrt(head_dim)``. Returns fp32 ``(rows, keys)``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().qsa_mqa_logits,
        q,
        k,
        row_starts,
        row_ends,
        score_scale,
    )


def qsa_mqa_logits_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: float = -1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Request-relative QSA MQA logits: fp32 ``(rows, width)``.

    Column ``j`` scores key ``row_starts[r] + j`` when ``j < row_ends[r] -
    row_starts[r]``, otherwise ``-inf``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().qsa_mqa_logits_relative,
        q,
        k,
        row_starts,
        row_ends,
        width,
        score_scale,
    )


def qsa_mqa_logits_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: float = -1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Paged QSA MQA decode logits: fp32 ``(batch, max_model_len)``.

    ``k_cache`` is ``(num_pages, page_size, 1, head_dim)``; positions past each
    row's context length are ``-inf``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().qsa_mqa_logits_decode,
        q,
        k_cache,
        page_table,
        context_lens,
        max_model_len,
        score_scale,
    )


def qsa_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Row-wise block top-k over ``logits[r, row_starts[r]:row_ends[r]]``.

    Returns int32 ``(rows, topk)`` indices relative to ``row_starts`` sorted by
    score descending (ties: smaller index first) and padded with ``-1``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().qsa_topk,
        logits,
        row_starts,
        row_ends,
        topk,
    )


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Expand compressed block indices into logical token indices.

    Mirrors sglang ``expand_qsa_block_indices``: valid blocks are expanded to
    ``block * compress_ratio + [0, compress_ratio)``, filtered to
    ``[0, sequence_lengths)``, compacted to the front, followed by the
    incomplete tail block ``[floor((query_positions + 1) / ratio) * ratio,
    query_positions]``. Returns int32 ``(rows, token_topk + compress_ratio - 1)``
    padded with ``-1``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().expand_qsa_block_indices,
        block_indices,
        query_positions,
        sequence_lengths,
        compress_ratio,
        token_topk,
    )


def gather_qsa_compressed_keys(
    compressed: torch.Tensor,
    token_slot_table: torch.Tensor,
    cu_blocks: torch.Tensor,
    total_blocks: int,
    max_blocks: int,
    compress_ratio: int,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Gather per-sequence compressed key rows into one packed tensor.

    Output row ``cu_blocks[s] + j`` copies
    ``compressed[token_slot_table[s, j * compress_ratio] / compress_ratio]``
    (raw dtype copy). Returns ``(total_blocks, heads, dim)``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().gather_qsa_compressed_keys,
        compressed,
        token_slot_table,
        cu_blocks,
        total_blocks,
        max_blocks,
        compress_ratio,
    )


def pack_qsa_prefill_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    cu_k: torch.Tensor,
    total_k: int,
    max_k: int,
    out_dtype: Optional[torch.dtype] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack selected prefill KV rows from a token pool into contiguous scratch.

    For request ``b`` and logical token ``t < cu_k[b + 1] - cu_k[b]``:
    ``packed[cu_k[b] + t] = k[req_to_token[req_indices[b], t]]`` (and same for
    ``v``). Returns ``(packed_k, packed_v)`` of shape ``(total_k, H, D)``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().pack_qsa_prefill_kv,
        k,
        v,
        req_to_token,
        req_indices,
        cu_k,
        total_k,
        max_k,
        out_dtype,
    )


def sparse_gqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float = -1.0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Sparse GQA prefill over packed sequences.

    ``indices`` holds request-relative token positions (``-1`` invalid) with
    shape ``(Tq, topk)`` or ``(Tq, Hk, topk)``. Query row ``i`` of a sequence
    attends ``min(topk, i + 1)`` entries (causal). ``cu_seqlens`` offsets both
    ``q`` and ``k``/``v``. ``scale <= 0`` selects ``1 / sqrt(head_dim)``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().sparse_gqa_prefill,
        q,
        k,
        v,
        indices,
        cu_seqlens,
        scale,
    )


def sparse_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float = -1.0,
    num_splits: int = 0,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Sparse GQA decode / MTP verify over KV-pool slots with split-K merge.

    ``q`` is ``(rows, Hq, D)``; each row attends logical positions
    ``indices[row]`` (``-1`` or ``>= seq_lens[row]`` invalid) resolved through
    ``req_to_token[row_req_indices[row]]``. MTP verify passes
    ``rows = batch * draft_tokens`` with repeated request indices and per-row
    sequence lengths. ``num_splits <= 0`` selects automatically.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().sparse_gqa_decode,
        q,
        k_cache,
        v_cache,
        req_to_token,
        row_req_indices,
        indices,
        seq_lens,
        scale,
        num_splits,
    )


def fake_quant_compressed_kv(
    x: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """FP4 (E2M1 + block-16 E4M3FN scale) fake quantization round-trip.

    For each 16-element block along the last dim:
    ``scale = e4m3(clamp(amax / 6, 2^-9, 448))``,
    ``q = round_fp4(clamp(x / scale, -6, 6))``, ``out = q * scale`` cast back to
    ``x.dtype``. Requires ``x.shape[-1] % 16 == 0``.
    """
    return call_with_stream(
        stream, _ext.get_namespace().fake_quant_compressed_kv, x
    )


def quantize_compressed_kv_fp4(
    x: torch.Tensor,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize to packed E2M1 codes and E4M3FN block-16 scales (uint8).

    Returns ``(codes (..., D / 2), scales (..., D / 16))`` with two nibbles per
    code byte (low nibble = even index).
    """
    return call_with_stream(
        stream, _ext.get_namespace().quantize_compressed_kv_fp4, x
    )


def dequant_compressed_kv_fp4(
    codes: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> torch.Tensor:
    """Dequantize packed E2M1 codes + E4M3FN block-16 scales.

    ``out_dtype`` defaults to ``torch.bfloat16``.
    """
    return call_with_stream(
        stream,
        _ext.get_namespace().dequant_compressed_kv_fp4,
        codes,
        scales,
        out_dtype,
    )
