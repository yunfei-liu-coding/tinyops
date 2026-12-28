"""Tests for tinyops.attention_decode (paged KV cache, GQA, split-K)."""
from __future__ import annotations

import math

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOL = {
    torch.float32: dict(rtol=2e-4, atol=2e-4),
    torch.float16: dict(rtol=4e-3, atol=4e-3),
    torch.bfloat16: dict(rtol=4e-2, atol=2e-2),
}


def _gather(cache, bt_row, seq_len, block_size):
    if seq_len == 0:
        return cache.new_zeros((0, cache.shape[1], cache.shape[3]))
    j = torch.arange(seq_len, device=cache.device)
    phys = bt_row[j // block_size].long()
    offs = j % block_size
    sel = cache[phys]  # (L, Hk, bs, D)
    idx = offs.view(-1, 1, 1, 1).expand(-1, sel.shape[1], 1, sel.shape[3])
    return sel.gather(2, idx).squeeze(2)  # (L, Hk, D)


def _ref(q, k_cache, v_cache, block_table, seq_lens, sm_scale=None, k_new=None, v_new=None,
         sink=None):
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.shape[-1])
    B, Hq, _ = q.shape
    Hk = k_cache.shape[1]
    block_size = k_cache.shape[2]
    group = Hq // Hk
    out = torch.empty_like(q)
    for b in range(B):
        seq_len = int(seq_lens[b].item())
        if seq_len == 0:
            out[b].zero_()
            continue
        cached_len = seq_len - 1 if k_new is not None else seq_len
        k = _gather(k_cache, block_table[b], cached_len, block_size).float()
        v = _gather(v_cache, block_table[b], cached_len, block_size).float()
        if k_new is not None:
            k = torch.cat([k, k_new[b].float().unsqueeze(0)], dim=0)
            v = torch.cat([v, v_new[b].float().unsqueeze(0)], dim=0)
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,lhd->hl", q[b].float(), k) * sm_scale
        if sink is not None:
            sink_col = sink.float().unsqueeze(-1)
            scores = torch.cat([scores, sink_col], dim=-1)
            p = torch.softmax(scores, dim=-1)[:, :-1]
        else:
            p = torch.softmax(scores, dim=-1)
        out[b] = torch.einsum("hl,lhd->hd", p, v).to(q.dtype)
    return out


def _make_inputs(device, dtype, b, hq, hk, head_dim, block_size, max_blocks, num_blocks, seq_lens):
    torch.manual_seed(0)
    q = torch.randn(b, hq, head_dim, dtype=torch.float32, device=device).to(dtype)
    k_cache = torch.randn(num_blocks, hk, block_size, head_dim, dtype=torch.float32, device=device).to(dtype)
    v_cache = torch.randn(num_blocks, hk, block_size, head_dim, dtype=torch.float32, device=device).to(dtype)
    block_table = torch.randperm(num_blocks, device=device)[: b * max_blocks].reshape(b, max_blocks)
    block_table = block_table.to(torch.int32).contiguous()
    seq = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    return q, k_cache, v_cache, block_table, seq


CONFIGS = [
    # (B, Hq, Hk, block_size, max_blocks, num_blocks, seq_lens)
    (3, 8, 2, 16, 4, 24, [0, 17, 63]),
    (2, 4, 4, 7, 10, 24, [3, 70]),
    (1, 2, 1, 16, 32, 64, [500]),
]
CONFIG_IDS = ["gqa_seqlen0", "mha_odd_block", "splitk"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("head_dim", [32, 64, 128, 256])
@pytest.mark.parametrize("config", CONFIGS, ids=CONFIG_IDS)
def test_attention_decode(device, dtype, head_dim, config):
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = config
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, head_dim, block_size, max_blocks, num_blocks, seq_lens
    )
    y = tinyops.attention_decode(q, kc, vc, bt, seq)
    assert y.shape == q.shape
    assert y.dtype == dtype and y.device == q.device and y.is_contiguous()
    torch.testing.assert_close(y, _ref(q, kc, vc, bt, seq), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize(
    "bt_dtype,seq_dtype",
    [(torch.int64, torch.int32), (torch.int32, torch.int64), (torch.int64, torch.int64)],
    ids=str,
)
def test_attention_decode_index_dtypes(device, dtype, bt_dtype, seq_dtype):
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = CONFIGS[0]
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, 64, block_size, max_blocks, num_blocks, seq_lens
    )
    bt = bt.to(bt_dtype)
    seq = seq.to(seq_dtype)
    y = tinyops.attention_decode(q, kc, vc, bt, seq)
    torch.testing.assert_close(y, _ref(q, kc, vc, bt, seq), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_sm_scale(device, dtype):
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = CONFIGS[0]
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, 64, block_size, max_blocks, num_blocks, seq_lens
    )
    scale = 0.37
    y = tinyops.attention_decode(q, kc, vc, bt, seq, sm_scale=scale)
    torch.testing.assert_close(y, _ref(q, kc, vc, bt, seq, sm_scale=scale), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_all_empty(device, dtype):
    b, hq, hk = 2, 4, 2
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, 64, 16, 4, 16, [0, 0]
    )
    y = tinyops.attention_decode(q, kc, vc, bt, seq)
    torch.testing.assert_close(y, torch.zeros_like(q), rtol=0, atol=0)


def test_attention_decode_cpu_seq_len_out_of_range():
    q, kc, vc, bt, seq = _make_inputs("cpu", torch.float32, 1, 2, 1, 32, 8, 2, 8, [0])
    seq[0] = 17
    with pytest.raises(RuntimeError, match="out of range"):
        tinyops.attention_decode(q, kc, vc, bt, seq)


def test_attention_decode_rejects_bad_inputs():
    q, kc, vc, bt, seq = _make_inputs("cpu", torch.float32, 2, 4, 2, 32, 8, 2, 8, [5, 9])
    with pytest.raises(RuntimeError, match="q must be 3-D"):
        tinyops.attention_decode(q.unsqueeze(0), kc, vc, bt, seq)
    with pytest.raises(RuntimeError, match="unsupported head_dim"):
        tinyops.attention_decode(
            torch.randn(2, 4, 48), torch.randn(8, 2, 8, 48), torch.randn(8, 2, 8, 48), bt, seq
        )
    with pytest.raises(RuntimeError, match="same shape"):
        tinyops.attention_decode(q, kc, vc[:, :, :4], bt, seq)
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.attention_decode(q, kc.half(), vc.half(), bt, seq)
    with pytest.raises(RuntimeError, match="seq_lens must be int32 or int64"):
        tinyops.attention_decode(q, kc, vc, bt, seq.float())
    with pytest.raises(RuntimeError, match="cache head_dim"):
        tinyops.attention_decode(
            q, torch.randn(8, 2, 8, 64), torch.randn(8, 2, 8, 64), bt, seq
        )
    with pytest.raises(RuntimeError, match="positive multiple of Hk"):
        tinyops.attention_decode(
            q, torch.randn(8, 3, 8, 32), torch.randn(8, 3, 8, 32), bt, seq
        )
    with pytest.raises(RuntimeError, match="block_table must be 2-D"):
        tinyops.attention_decode(q, kc, vc, bt.reshape(-1), seq)
    with pytest.raises(RuntimeError, match="block_table must be 2-D"):
        tinyops.attention_decode(q, kc, vc, bt[:1], seq)
    with pytest.raises(RuntimeError, match="seq_lens must be 1-D"):
        tinyops.attention_decode(q, kc, vc, bt, seq[:1])
    with pytest.raises(RuntimeError, match="block_table must be int32 or int64"):
        tinyops.attention_decode(q, kc, vc, bt.float(), seq)
    with pytest.raises(RuntimeError, match="seq_lens must be int32 or int64"):
        tinyops.attention_decode(q, kc, vc, bt, seq.float())
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.attention_decode(q, kc, vc, bt.t().contiguous().t(), seq)
    with pytest.raises(RuntimeError, match="sm_scale must be positive"):
        tinyops.attention_decode(q, kc, vc, bt, seq, sm_scale=0.0)
    with pytest.raises(RuntimeError, match="dtype must be float32"):
        tinyops.attention_decode(q.double(), kc.double(), vc.double(), bt, seq)


def test_attention_decode_torch_ops_namespace():
    q, kc, vc, bt, seq = _make_inputs("cpu", torch.float32, 2, 4, 2, 32, 8, 2, 8, [5, 9])
    torch.testing.assert_close(
        torch.ops.tinyops.attention_decode(q, kc, vc, bt, seq, 1.0 / math.sqrt(32)),
        tinyops.attention_decode(q, kc, vc, bt, seq),
        **TOL[torch.float32],
    )


NEW_TOKEN_CONFIGS = [
    # (B, Hq, Hk, block_size, max_blocks, num_blocks, seq_lens)
    (2, 8, 2, 16, 4, 24, [1, 17]),
    (2, 4, 4, 7, 10, 24, [3, 70]),
    (1, 2, 1, 16, 32, 64, [500]),
]
NEW_TOKEN_CONFIG_IDS = ["new_token_only", "mha_odd_block", "splitk"]


def _make_new_tokens(q, hk, dtype):
    torch.manual_seed(1)
    b, _, d = q.shape
    k_new = torch.randn(b, hk, d, dtype=torch.float32, device=q.device).to(dtype)
    v_new = torch.randn(b, hk, d, dtype=torch.float32, device=q.device).to(dtype)
    return k_new, v_new


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("head_dim", [32, 128])
@pytest.mark.parametrize("config", NEW_TOKEN_CONFIGS, ids=NEW_TOKEN_CONFIG_IDS)
def test_attention_decode_new_token(device, dtype, head_dim, config):
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = config
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, head_dim, block_size, max_blocks, num_blocks, seq_lens
    )
    k_new, v_new = _make_new_tokens(q, hk, dtype)
    y = tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new)
    torch.testing.assert_close(y, _ref(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_new_token_matches_cache_write(device, dtype):
    """Writing the new token into the cache and reading it back matches k_new/v_new."""
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = NEW_TOKEN_CONFIGS[0]
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, 64, block_size, max_blocks, num_blocks, seq_lens
    )
    k_new, v_new = _make_new_tokens(q, hk, dtype)
    kc_written, vc_written = kc.clone(), vc.clone()
    for row in range(b):
        pos = int(seq[row].item()) - 1
        phys = int(bt[row, pos // block_size].item())
        kc_written[phys, :, pos % block_size, :] = k_new[row]
        vc_written[phys, :, pos % block_size, :] = v_new[row]
    y_new = tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new)
    y_cache = tinyops.attention_decode(q, kc_written, vc_written, bt, seq)
    torch.testing.assert_close(y_new, y_cache, **TOL[dtype])


def test_attention_decode_new_token_rejects_bad_inputs():
    q, kc, vc, bt, seq = _make_inputs("cpu", torch.float32, 2, 4, 2, 32, 8, 2, 8, [5, 9])
    k_new, v_new = _make_new_tokens(q, 2, torch.float32)
    with pytest.raises(RuntimeError, match="must be given together"):
        tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new)
    with pytest.raises(RuntimeError, match="must be given together"):
        tinyops.attention_decode(q, kc, vc, bt, seq, v_new=v_new)
    with pytest.raises(RuntimeError, match="k_new / v_new must be 3-D"):
        tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new[:, None], v_new=v_new[:, None])
    with pytest.raises(RuntimeError, match="must have shape"):
        tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new[:1], v_new=v_new[:1])
    with pytest.raises(RuntimeError, match="same dtype"):
        tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new.half(), v_new=v_new.half())
    with pytest.raises(RuntimeError, match="must be contiguous"):
        tinyops.attention_decode(
            q, kc, vc, bt, seq, k_new=k_new.transpose(1, 2).contiguous().transpose(1, 2),
            v_new=v_new,
        )
    seq0 = seq.clone()
    seq0[0] = 0
    with pytest.raises(RuntimeError, match="seq_len must be >= 1"):
        tinyops.attention_decode(q, kc, vc, bt, seq0, k_new=k_new, v_new=v_new)


requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_cuda_graph(dtype):
    device = torch.device("cuda:0")
    b, hq, hk, head_dim, block_size, max_blocks, num_blocks = 1, 2, 1, 128, 16, 32, 64
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, head_dim, block_size, max_blocks, num_blocks, [300]
    )
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.attention_decode(q, kc, vc, bt, seq)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.attention_decode(q, kc, vc, bt, seq)

    for new_len, seed in [(500, 11), (17, 12), (0, 13), (256, 14)]:
        torch.manual_seed(seed)
        kc.copy_(torch.randn_like(kc))
        vc.copy_(torch.randn_like(vc))
        q.copy_(torch.randn_like(q))
        bt.copy_(torch.randperm(num_blocks, device=device)[:max_blocks].reshape(1, max_blocks).to(bt.dtype))
        seq.fill_(new_len)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, _ref(q, kc, vc, bt, seq), **TOL[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_new_token_cuda_graph(dtype):
    device = torch.device("cuda:0")
    b, hq, hk, head_dim, block_size, max_blocks, num_blocks = 1, 2, 1, 128, 16, 32, 64
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, head_dim, block_size, max_blocks, num_blocks, [300]
    )
    k_new, v_new = _make_new_tokens(q, hk, dtype)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new)

    for new_len, seed in [(500, 21), (17, 22), (1, 23), (256, 24)]:
        torch.manual_seed(seed)
        kc.copy_(torch.randn_like(kc))
        vc.copy_(torch.randn_like(vc))
        q.copy_(torch.randn_like(q))
        k_new.copy_(torch.randn_like(k_new))
        v_new.copy_(torch.randn_like(v_new))
        bt.copy_(
            torch.randperm(num_blocks, device=device)[:max_blocks].reshape(1, max_blocks).to(bt.dtype)
        )
        seq.fill_(new_len)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            out, _ref(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new), **TOL[dtype]
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_new_token_non_default_stream(dtype):
    device = torch.device("cuda:0")
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = NEW_TOKEN_CONFIGS[2]
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, 128, block_size, max_blocks, num_blocks, seq_lens
    )
    k_new, v_new = _make_new_tokens(q, hk, dtype)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new)
    stream.synchronize()
    torch.testing.assert_close(y, _ref(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new), **TOL[dtype])


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_non_default_stream(dtype):
    device = torch.device("cuda:0")
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = CONFIGS[2]
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, 128, block_size, max_blocks, num_blocks, seq_lens
    )
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        y = tinyops.attention_decode(q, kc, vc, bt, seq)
    stream.synchronize()
    torch.testing.assert_close(y, _ref(q, kc, vc, bt, seq), **TOL[dtype])


# --------------------------------------------------------------------------- #
# attention sink
# --------------------------------------------------------------------------- #
def _make_sink(hq, device, seed=7):
    torch.manual_seed(seed)
    return torch.randn(hq, device=device, dtype=torch.float32)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("head_dim", [32, 128])
@pytest.mark.parametrize("config", CONFIGS, ids=CONFIG_IDS)
def test_attention_decode_sink(device, dtype, head_dim, config):
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = config
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, head_dim, block_size, max_blocks, num_blocks, seq_lens
    )
    sink = _make_sink(hq, device)
    y = tinyops.attention_decode(q, kc, vc, bt, seq, sink=sink)
    assert y.shape == q.shape and y.dtype == dtype
    torch.testing.assert_close(y, _ref(q, kc, vc, bt, seq, sink=sink), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_sink_extremes(device, dtype):
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = CONFIGS[0]
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, 64, block_size, max_blocks, num_blocks, seq_lens
    )
    # -inf sink behaves like no sink.
    sink_neg = torch.full((hq,), -math.inf, device=device, dtype=torch.float32)
    y_neg = tinyops.attention_decode(q, kc, vc, bt, seq, sink=sink_neg)
    y_none = tinyops.attention_decode(q, kc, vc, bt, seq)
    torch.testing.assert_close(y_neg, y_none, **TOL[dtype])
    # Huge positive sink dominates the denominator -> near-zero output.
    sink_big = torch.full((hq,), 1e4, device=device, dtype=torch.float32)
    y_big = tinyops.attention_decode(q, kc, vc, bt, seq, sink=sink_big)
    assert torch.isfinite(y_big).all()
    torch.testing.assert_close(y_big, torch.zeros_like(y_big), **TOL[dtype])
    # Mixed per-head values (including row with seq_len == 0).
    sink = torch.tensor(
        [3.0, -2.0, 0.0, 8.0, 1.5, -4.0, 2.5, 0.5], device=device, dtype=torch.float32
    )
    assert sink.numel() == hq
    y = tinyops.attention_decode(q, kc, vc, bt, seq, sink=sink)
    torch.testing.assert_close(y, _ref(q, kc, vc, bt, seq, sink=sink), **TOL[dtype])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_sink_with_new_token(device, dtype):
    b, hq, hk, block_size, max_blocks, num_blocks, seq_lens = NEW_TOKEN_CONFIGS[0]
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, 64, block_size, max_blocks, num_blocks, seq_lens
    )
    k_new, v_new = _make_new_tokens(q, hk, dtype)
    sink = _make_sink(hq, device, seed=8)
    y = tinyops.attention_decode(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new, sink=sink)
    torch.testing.assert_close(
        y, _ref(q, kc, vc, bt, seq, k_new=k_new, v_new=v_new, sink=sink), **TOL[dtype]
    )


def test_attention_decode_sink_validation():
    q, kc, vc, bt, seq = _make_inputs("cpu", torch.float32, 2, 4, 2, 32, 8, 2, 8, [5, 9])
    with pytest.raises(RuntimeError, match="sink must be 1-D"):
        tinyops.attention_decode(q, kc, vc, bt, seq, sink=torch.zeros(2, 2))
    with pytest.raises(RuntimeError, match="sink must be 1-D"):
        tinyops.attention_decode(q, kc, vc, bt, seq, sink=torch.zeros(3))
    with pytest.raises(RuntimeError, match="sink must be float32"):
        tinyops.attention_decode(q, kc, vc, bt, seq, sink=torch.zeros(4, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="sink must be contiguous"):
        tinyops.attention_decode(
            q, kc, vc, bt, seq, sink=torch.zeros(8)[::2]
        )


@requires_cuda
def test_attention_decode_sink_device_mismatch():
    q, kc, vc, bt, seq = _make_inputs("cpu", torch.float32, 2, 4, 2, 32, 8, 2, 8, [5, 9])
    with pytest.raises(RuntimeError, match="sink must be on the same device"):
        tinyops.attention_decode(
            q.cuda(), kc.cuda(), vc.cuda(), bt.cuda(), seq.cuda(), sink=torch.zeros(4)
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_attention_decode_sink_cuda_graph(dtype):
    device = torch.device("cuda:0")
    b, hq, hk, head_dim, block_size, max_blocks, num_blocks = 1, 2, 1, 128, 16, 32, 64
    q, kc, vc, bt, seq = _make_inputs(
        device, dtype, b, hq, hk, head_dim, block_size, max_blocks, num_blocks, [300]
    )
    sink = _make_sink(hq, device, seed=9)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(3):
            _ = tinyops.attention_decode(q, kc, vc, bt, seq, sink=sink)
    torch.cuda.current_stream(device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = tinyops.attention_decode(q, kc, vc, bt, seq, sink=sink)
    for new_len, seed in [(500, 31), (17, 32), (256, 33)]:
        torch.manual_seed(seed)
        kc.copy_(torch.randn_like(kc))
        vc.copy_(torch.randn_like(vc))
        q.copy_(torch.randn_like(q))
        sink.copy_(torch.randn_like(sink))
        bt.copy_(
            torch.randperm(num_blocks, device=device)[:max_blocks].reshape(1, max_blocks).to(bt.dtype)
        )
        seq.fill_(new_len)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, _ref(q, kc, vc, bt, seq, sink=sink), **TOL[dtype])
