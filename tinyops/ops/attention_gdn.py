"""Gated DeltaNet (GDN) attention core (Qwen3.5 linear attention)."""
from __future__ import annotations

import math
from typing import Optional

import torch

from .. import _ext
from ._stream import call_with_stream


def attention_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    l2norm_eps: float = 1e-6,
    initial_state: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    state_indices: Optional[torch.Tensor] = None,
    output_state_indices: Optional[torch.Tensor] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run the gated delta rule (Qwen3.5 GatedDeltaNet core).

    For each value head ``hv`` with state ``S`` of shape ``(D_v, D_k)`` in
    float32 (value-major rows), per token ``t``::

        g      = -exp(a_log[hv]) * softplus(a[t, hv] + dt_bias[hv])
        alpha  = exp(g)
        beta   = sigmoid(b[t, hv])
        S      = alpha * S
        delta  = beta * (v[t, hv] - S @ k[t, hk])
        S      = S + delta @ k[t, hk]^T
        o[t]   = scale * (S @ q[t, hk])

    where ``hk = hv // (HV // H)`` maps value heads to key/query heads (GVA).
    With ``use_qk_l2norm`` (default), ``q`` and ``k`` are L2-normalized per
    head in fp32 (``x * rsqrt(sum(x^2) + l2norm_eps)``) before use. The state
    recurrence is exact and causal; the same kernel serves prefill and decode.

    Parameters
    ----------
    q, k : torch.Tensor
        Contiguous ``(batch, seq, H, D)`` (padded) or ``(tokens, H, D)``
        (ragged, requires ``cu_seqlens``) tensors, same dtype as ``v``.
    v : torch.Tensor
        Contiguous ``(batch, seq, HV, D)`` or ``(tokens, HV, D)``, ``HV`` a
        multiple of ``H``. Dtype float32 / float16 / bfloat16.
    a, b : torch.Tensor
        Contiguous gate logits of shape ``(batch, seq, HV)`` or
        ``(tokens, HV)``, same dtype as ``v``.
    a_log : torch.Tensor
        Contiguous float32 ``(HV,)`` decay parameter.
    dt_bias : torch.Tensor
        Contiguous ``(HV,)`` bias (float32 / float16 / bfloat16).
    scale : float, optional
        Output scale, defaults to ``1 / sqrt(D)``.
    use_qk_l2norm : bool
        Whether to L2-normalize ``q`` / ``k`` per head in fp32.
    l2norm_eps : float
        Epsilon added to the squared norm before ``rsqrt``.
    initial_state : torch.Tensor, optional
        Contiguous float32 state ``(batch, HV, D, D)``, or a state pool
        ``(num_slots, HV, D, D)`` when ``state_indices`` is given.
    output_state : torch.Tensor, optional
        Contiguous float32 ``(batch, HV, D, D)`` receiving the final state.
        When omitted and ``initial_state`` is given, ``initial_state`` is
        updated in place.
    cu_seqlens : torch.Tensor, optional
        int32/int64 ``(batch + 1,)`` cumulative token offsets for ragged 3-D
        inputs (must be ``None`` for padded 4-D inputs).
    state_indices : torch.Tensor, optional
        Decode-only int32/int64 ``(batch,)`` pool slot indices into
        ``initial_state``. Negative or out-of-range entries are inactive: their
        output rows are zero and no state is written.
    output_state_indices : torch.Tensor, optional
        Decode-only int32/int64 ``(batch,)`` output pool slots (defaults to
        ``state_indices``); the pool is updated in place.
    stream : torch.cuda.Stream, optional
        CUDA stream to enqueue the kernel on; ``None`` (default) uses the
        current stream. Must belong to the same device as ``q``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor | None]
        ``(out, final_state)`` where ``out`` has the shape/dtype/device of
        ``v``. ``final_state`` is ``output_state`` if given, else
        ``initial_state`` (updated in place), else ``None``.
    """
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    results = call_with_stream(
        stream,
        _ext.get_namespace().attention_gdn,
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        float(scale),
        bool(use_qk_l2norm),
        float(l2norm_eps),
        initial_state,
        output_state,
        cu_seqlens,
        state_indices,
        output_state_indices,
    )
    out = results[0]
    final_state = results[1] if len(results) > 1 else None
    return out, final_state
