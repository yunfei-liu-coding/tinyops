"""Tests for tinyops.qwen4_ngram_hash (Qwen4 PLE 3-token n-gram hash)."""
from __future__ import annotations

from functools import lru_cache

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")

HEADS = 16
HEADS_PER_NGRAM = 8
EOS = 151645
UNIGRAM_VOCAB = 151936
MASK64 = (1 << 64) - 1
SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PRIME_1 = 10007


def _splitmix64(x: int) -> int:
    x = (x + SPLITMIX_GAMMA) & MASK64
    x = ((x ^ (x >> 30)) * SPLITMIX_M1) & MASK64
    x = ((x ^ (x >> 27)) * SPLITMIX_M2) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _layer_multipliers(seed: int = 1234, layer_index: int = 0) -> list[int]:
    """Mirror Qwen4ExpNGramEmbedding._build_layer_multipliers."""
    max_long = (1 << 63) - 1
    m_max = max_long // max(UNIGRAM_VOCAB, 1)
    half_bound = max(1, m_max // 2)
    base_seed = seed + PRIME_1 * layer_index
    values = []
    for idx in range(3):
        x0 = (base_seed + SPLITMIX_GAMMA * (idx + 1)) & MASK64
        mixed = _splitmix64(x0)
        values.append(int(2 * (mixed % half_bound) + 1))
    return values


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _next_prime(n: int) -> int:
    p = n + 1
    while not _is_prime(p):
        p += 1
    return p


@lru_cache(maxsize=None)
def _head_vocab_and_offsets(base: int = 20_000_000, layer_index: int = 0):
    """Mirror Qwen4ExpNGramEmbedding._build_head_vocab_and_offsets."""
    sizes, offsets, total = [], [], 0
    for head_idx in range(HEADS):
        global_head_idx = layer_index * HEADS + head_idx
        prime = base - 1
        for _ in range(global_head_idx + 1):
            prime = _next_prime(prime)
        sizes.append(prime)
        offsets.append(total)
        total += prime
    return tuple(sizes), tuple(offsets)


def _make_params(device, layer_index: int = 0, base: int = 20_000_000):
    mult = torch.tensor(_layer_multipliers(layer_index=layer_index), dtype=torch.int64, device=device)
    sizes, offsets = _head_vocab_and_offsets(base, layer_index)
    return (
        mult,
        torch.tensor(sizes, dtype=torch.int64, device=device),
        torch.tensor(offsets, dtype=torch.int64, device=device),
    )


def _ref(contexts, multipliers, vocab_sizes, offsets, eos_token_id):
    """Per-window reference matching Qwen4ExpNGramEmbedding._hash_contexts."""
    t0, t1, t2 = contexts[:, 0], contexts[:, 1], contexts[:, 2]
    eos = torch.full_like(t0, eos_token_id)
    p1 = torch.where(t1 == eos_token_id, eos, t1)
    p2 = torch.where((t0 == eos_token_id) | (t1 == eos_token_id), eos, t0)
    mixed2 = (t2 * multipliers[0]) ^ (p1 * multipliers[1])
    mixed3 = mixed2 ^ (p2 * multipliers[2])
    ids = []
    for h in range(HEADS):
        mixed = mixed2 if h < HEADS_PER_NGRAM else mixed3
        ids.append(torch.remainder(mixed, vocab_sizes[h]) + offsets[h])
    return torch.stack(ids, dim=-1)


def _shift_right_ignore_eos(tensor, n, eos_token_id):
    batch_size, seq_len = tensor.shape
    idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
    eos_pos = torch.where(tensor == eos_token_id, idx, torch.full_like(idx, -1))
    prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat(
        [torch.full((batch_size, 1), -1, dtype=idx.dtype, device=tensor.device), prev_eos_inclusive[:, :-1]],
        dim=1,
    )
    segment_start = prev_eos + 1
    pos_in_segment = idx.unsqueeze(0) - segment_start
    src_idx = idx - n
    gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
    shifted = tensor.gather(dim=1, index=gather_idx)
    valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
    return torch.where(valid_mask, shifted, torch.full_like(tensor, eos_token_id))


def _full_sequence_ref(seq, multipliers, vocab_sizes, offsets, eos_token_id):
    """Full-sequence eager reference (shifted tokens + _hash_contexts)."""
    shifted = [seq] + [_shift_right_ignore_eos(seq, s, eos_token_id) for s in (1, 2)]
    mixed2 = (shifted[0] * multipliers[0]) ^ (shifted[1] * multipliers[1])
    mixed3 = mixed2 ^ (shifted[2] * multipliers[2])
    ids2 = torch.stack(
        [torch.remainder(mixed2, vocab_sizes[h]) + offsets[h] for h in range(HEADS_PER_NGRAM)],
        dim=-1,
    )
    ids3 = torch.stack(
        [torch.remainder(mixed3, vocab_sizes[h]) + offsets[h] for h in range(HEADS_PER_NGRAM, HEADS)],
        dim=-1,
    )
    return torch.cat([ids2, ids3], dim=-1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eos_token_id", [0, EOS], ids=["eos0", "eos_std"])
@pytest.mark.parametrize("tokens", [0, 1, 2, 7, 15, 16, 17, 64, 255, 256, 257, 1024])
def test_qwen4_ngram_hash_basic(device, eos_token_id, tokens):
    torch.manual_seed(tokens + 11)
    mult, vocab_sizes, offsets = _make_params(device)
    contexts = torch.randint(0, UNIGRAM_VOCAB, (tokens, 3), dtype=torch.int64, device=device)
    if tokens > 0:
        # Sprinkle a few EOS tokens into the windows.
        contexts[::5, 1] = eos_token_id
        contexts[::7, 0] = eos_token_id
    before = [t.clone() for t in (contexts, mult, vocab_sizes, offsets)]

    out = tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets, eos_token_id)

    ref = _ref(contexts, mult, vocab_sizes, offsets, eos_token_id)
    assert out.shape == (tokens, HEADS)
    assert out.dtype == torch.int64
    assert out.device == contexts.device
    assert out.is_contiguous()
    assert torch.equal(out, ref)
    if tokens > 0:
        assert torch.all(out >= offsets)
        assert torch.all(out < offsets + vocab_sizes)
    for t, b in zip((contexts, mult, vocab_sizes, offsets), before):
        assert torch.equal(t, b)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "t0,t1,t2",
    [
        (10, 11, 12),  # no eos
        (EOS, 11, 12),  # eos two tokens back
        (10, EOS, 12),  # eos one token back
        (10, 11, EOS),  # current token is eos
        (EOS, EOS, 12),  # eos two and one token back
        (EOS, 11, EOS),
        (10, EOS, EOS),
        (EOS, EOS, EOS),  # all eos
    ],
    ids=["none", "t0", "t1", "t2", "t0t1", "t0t2", "t1t2", "all"],
)
def test_qwen4_ngram_hash_eos_patterns(device, t0, t1, t2):
    mult, vocab_sizes, offsets = _make_params(device)
    contexts = torch.tensor([[t0, t1, t2]], dtype=torch.int64, device=device)
    out = tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets, EOS)
    ref = _ref(contexts, mult, vocab_sizes, offsets, EOS)
    assert torch.equal(out, ref)

    # Explicit formula check for the 2-gram / 3-gram heads.
    p1 = EOS if t1 == EOS else t1
    p2 = EOS if (t0 == EOS or t1 == EOS) else t0
    mixed2 = (t2 * mult[0]) ^ (p1 * mult[1])
    mixed3 = mixed2 ^ (p2 * mult[2])
    for h in range(HEADS):
        mixed = mixed2 if h < HEADS_PER_NGRAM else mixed3
        expected = torch.remainder(mixed, vocab_sizes[h]) + offsets[h]
        assert int(out[0, h].item()) == int(expected.item())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "mult_values,tokens,vocab_values",
    [
        # Large multipliers -> negative (high-bit-set) mixed values, floor-mod.
        ([0x7FFFFFFFFFFFFFFD, 0x3FFFFFFFFFFFFFF1, 0x5FFFFFFFFFFFFFE3], [-5, 3, 0], [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]),
        # int64 extremes in contexts and multipliers.
        ([-(1 << 63), -3, (1 << 63) - 1], [-(1 << 63), (1 << 63) - 1, -1], [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59]),
        # vocab_size == 1 -> remainder is always 0, ids equal offsets.
        ([1, 2, 3], [100, 200, 300], [1] * HEADS),
        # Negative multipliers with small vocab sizes.
        ([-7, -13, -29], [-3, -5, -7], [4, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 21, 22, 24, 25, 26]),
    ],
    ids=["large_negative_mixed", "int64_extremes", "unit_vocab", "negative_multipliers"],
)
def test_qwen4_ngram_hash_negative_and_extremes(device, mult_values, tokens, vocab_values):
    torch.manual_seed(3)
    contexts = torch.randint(-1000, 1000, (24, 3), dtype=torch.int64, device=device)
    contexts[0] = torch.tensor(tokens, dtype=torch.int64, device=device)
    mult = torch.tensor(mult_values, dtype=torch.int64, device=device)
    vocab_sizes = torch.tensor(vocab_values, dtype=torch.int64, device=device)
    offsets = torch.arange(HEADS, dtype=torch.int64, device=device) * 17

    out = tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets, 2)
    ref = _ref(contexts, mult, vocab_sizes, offsets, 2)
    assert torch.equal(out, ref)
    assert torch.all(out >= offsets)
    assert torch.all(out < offsets + vocab_sizes)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "batch,seq_len,eos_positions",
    [
        (1, 8, [3]),
        (2, 16, [0, 5, 6, 12]),
        (3, 5, [0, 1, 2, 3, 4]),
        (2, 10, [1, 3, 5, 7, 9]),
    ],
    ids=["single", "multi", "all_eos", "alternating"],
)
def test_qwen4_ngram_hash_matches_full_sequence_path(device, batch, seq_len, eos_positions):
    """The per-window kernel matches the full-sequence shifted-token reference."""
    torch.manual_seed(batch * 100 + seq_len)
    mult, vocab_sizes, offsets = _make_params(device)
    seq = torch.randint(0, UNIGRAM_VOCAB, (batch, seq_len), dtype=torch.int64, device=device)
    for b in range(batch):
        for pos in eos_positions:
            seq[b, pos] = EOS
    contexts = torch.stack([seq[:, :-2], seq[:, 1:-1], seq[:, 2:]], dim=-1).reshape(-1, 3)

    out = tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets, EOS)
    ref = _full_sequence_ref(seq, mult, vocab_sizes, offsets, EOS)[:, 2:, :].reshape(-1, HEADS)
    assert out.shape == ref.shape
    assert torch.equal(out, ref)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layer_index", [0, 3])
@pytest.mark.parametrize("tokens", [64, 4096])
def test_qwen4_ngram_hash_realistic_qwen4_config(device, layer_index, tokens):
    torch.manual_seed(5 + layer_index)
    mult, vocab_sizes, offsets = _make_params(device, layer_index=layer_index)
    contexts = torch.randint(0, UNIGRAM_VOCAB, (tokens, 3), dtype=torch.int64, device=device)
    contexts[::11, 1] = EOS

    out = tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets, EOS)
    ref = _ref(contexts, mult, vocab_sizes, offsets, EOS)
    assert torch.equal(out, ref)
    assert torch.all(out >= offsets)
    assert torch.all(out < offsets + vocab_sizes)
    # Total padded vocab ~ 16 * 20M; every id must fit comfortably in int64.
    assert int(out.max().item()) < int((offsets + vocab_sizes).max().item())


@pytest.mark.parametrize("device", DEVICES)
def test_qwen4_ngram_hash_head_dependencies(device):
    mult, vocab_sizes, offsets = _make_params(device)
    base = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int64, device=device)
    out = tinyops.qwen4_ngram_hash(base, mult, vocab_sizes, offsets, EOS)

    # t0 only feeds the 3-gram heads (8..15).
    changed_t0 = base.clone()
    changed_t0[:, 0] += 12345
    out_t0 = tinyops.qwen4_ngram_hash(changed_t0, mult, vocab_sizes, offsets, EOS)
    assert torch.equal(out_t0[:, :HEADS_PER_NGRAM], out[:, :HEADS_PER_NGRAM])
    assert not torch.equal(out_t0[:, HEADS_PER_NGRAM:], out[:, HEADS_PER_NGRAM:])

    # t1 and t2 feed both head groups.
    changed_t1 = base.clone()
    changed_t1[:, 1] += 12345
    out_t1 = tinyops.qwen4_ngram_hash(changed_t1, mult, vocab_sizes, offsets, EOS)
    assert not torch.equal(out_t1[:, :HEADS_PER_NGRAM], out[:, :HEADS_PER_NGRAM])
    assert not torch.equal(out_t1[:, HEADS_PER_NGRAM:], out[:, HEADS_PER_NGRAM:])

    changed_t2 = base.clone()
    changed_t2[:, 2] += 12345
    out_t2 = tinyops.qwen4_ngram_hash(changed_t2, mult, vocab_sizes, offsets, EOS)
    assert not torch.equal(out_t2[:, :HEADS_PER_NGRAM], out[:, :HEADS_PER_NGRAM])
    assert not torch.equal(out_t2[:, HEADS_PER_NGRAM:], out[:, HEADS_PER_NGRAM:])

    # multipliers[2] only affects the 3-gram heads.
    mult2 = mult.clone()
    mult2[2] += 2
    out_m2 = tinyops.qwen4_ngram_hash(base, mult2, vocab_sizes, offsets, EOS)
    assert torch.equal(out_m2[:, :HEADS_PER_NGRAM], out[:, :HEADS_PER_NGRAM])
    assert not torch.equal(out_m2[:, HEADS_PER_NGRAM:], out[:, HEADS_PER_NGRAM:])


def test_qwen4_ngram_hash_validation():
    contexts = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64)
    mult, vocab_sizes, offsets = _make_params("cpu")

    with pytest.raises(RuntimeError, match="contexts must be int64"):
        tinyops.qwen4_ngram_hash(contexts.int(), mult, vocab_sizes, offsets, 0)
    with pytest.raises(RuntimeError, match="contexts must be contiguous"):
        tinyops.qwen4_ngram_hash(contexts.t().contiguous().t(), mult, vocab_sizes, offsets, 0)
    with pytest.raises(RuntimeError, match="contexts must be 2-D"):
        tinyops.qwen4_ngram_hash(contexts.reshape(-1), mult, vocab_sizes, offsets, 0)
    with pytest.raises(RuntimeError, match="contexts must be 2-D"):
        tinyops.qwen4_ngram_hash(contexts.unsqueeze(0), mult, vocab_sizes, offsets, 0)
    with pytest.raises(RuntimeError, match="must have 3 columns"):
        tinyops.qwen4_ngram_hash(torch.zeros(2, 4, dtype=torch.int64), mult, vocab_sizes, offsets, 0)

    with pytest.raises(RuntimeError, match="multipliers must be int64"):
        tinyops.qwen4_ngram_hash(contexts, mult.int(), vocab_sizes, offsets, 0)
    with pytest.raises(RuntimeError, match="multipliers must be contiguous"):
        tinyops.qwen4_ngram_hash(
            contexts, torch.arange(6, dtype=torch.int64)[::2], vocab_sizes, offsets, 0
        )
    with pytest.raises(RuntimeError, match="multipliers must hold 3 values"):
        tinyops.qwen4_ngram_hash(contexts, torch.ones(2, dtype=torch.int64), vocab_sizes, offsets, 0)

    with pytest.raises(RuntimeError, match="vocab_sizes must be int64"):
        tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes.int(), offsets, 0)
    with pytest.raises(RuntimeError, match="vocab_sizes must be contiguous"):
        tinyops.qwen4_ngram_hash(
            contexts, mult, torch.arange(32, dtype=torch.int64)[::2], offsets, 0
        )
    with pytest.raises(RuntimeError, match="vocab_sizes must hold 16 values"):
        tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes[:8], offsets, 0)
    bad_vocab = vocab_sizes.clone()
    bad_vocab[3] = 0
    with pytest.raises(RuntimeError, match="vocab_sizes\\[3\\] must be > 0"):
        tinyops.qwen4_ngram_hash(contexts, mult, bad_vocab, offsets, 0)
    bad_vocab[3] = -7
    with pytest.raises(RuntimeError, match="vocab_sizes\\[3\\] must be > 0"):
        tinyops.qwen4_ngram_hash(contexts, mult, bad_vocab, offsets, 0)

    with pytest.raises(RuntimeError, match="offsets must be int64"):
        tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets.int(), 0)
    with pytest.raises(RuntimeError, match="offsets must be contiguous"):
        tinyops.qwen4_ngram_hash(
            contexts, mult, vocab_sizes, torch.arange(32, dtype=torch.int64)[::2], 0
        )
    with pytest.raises(RuntimeError, match="offsets must hold 16 values"):
        tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets[:4], 0)

    if CUDA_AVAILABLE:
        with pytest.raises(RuntimeError, match="same device as contexts"):
            tinyops.qwen4_ngram_hash(contexts, mult.cuda(), vocab_sizes, offsets, 0)
        with pytest.raises(RuntimeError, match="same device as contexts"):
            tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes.cuda(), offsets, 0)
        with pytest.raises(RuntimeError, match="same device as contexts"):
            tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets.cuda(), 0)


def test_qwen4_ngram_hash_torch_ops_namespace():
    mult, vocab_sizes, offsets = _make_params("cpu")
    contexts = torch.tensor([[1, 2, 3], [EOS, 5, 6], [7, EOS, 9]], dtype=torch.int64)
    out = torch.ops.tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets, EOS)
    assert torch.equal(out, _ref(contexts, mult, vocab_sizes, offsets, EOS))


@requires_cuda
@pytest.mark.parametrize("tokens", [1, 64, 1024], ids=["decode", "medium", "large"])
def test_qwen4_ngram_hash_cuda_graph_capture_replay(tokens):
    device = torch.device("cuda:0")
    mult, vocab_sizes, offsets = _make_params(device)
    static_contexts = torch.randint(0, UNIGRAM_VOCAB, (tokens, 3), dtype=torch.int64, device=device)

    side_stream = torch.cuda.Stream(device=device)
    side_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            _ = tinyops.qwen4_ngram_hash(static_contexts, mult, vocab_sizes, offsets, EOS)
    torch.cuda.current_stream(device).wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = tinyops.qwen4_ngram_hash(static_contexts, mult, vocab_sizes, offsets, EOS)

    for seed in (1, 2):
        torch.manual_seed(seed)
        new_contexts = torch.randint(0, UNIGRAM_VOCAB, (tokens, 3), dtype=torch.int64, device=device)
        new_contexts[::3, 1] = EOS
        static_contexts.copy_(new_contexts)
        graph.replay()
        ref = _ref(static_contexts, mult, vocab_sizes, offsets, EOS)
        assert torch.equal(static_out, ref)


@requires_cuda
def test_qwen4_ngram_hash_non_default_stream():
    device = torch.device("cuda:0")
    torch.manual_seed(9)
    mult, vocab_sizes, offsets = _make_params(device)
    contexts = torch.randint(0, UNIGRAM_VOCAB, (1024, 3), dtype=torch.int64, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream):
        out = tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets, EOS)
    stream.synchronize()

    assert torch.equal(out, _ref(contexts, mult, vocab_sizes, offsets, EOS))


@requires_cuda
def test_qwen4_ngram_hash_grid_stride_large():
    """More outputs than the 65535-block cap (tokens > 1,048,560) exercises grid-stride."""
    device = torch.device("cuda:0")
    tokens = 1_100_000
    torch.manual_seed(13)
    mult, vocab_sizes, offsets = _make_params(device)
    contexts = torch.randint(0, UNIGRAM_VOCAB, (tokens, 3), dtype=torch.int64, device=device)
    contexts[::997, 1] = EOS

    out = tinyops.qwen4_ngram_hash(contexts, mult, vocab_sizes, offsets, EOS)
    assert out.shape == (tokens, HEADS)
    chunk = 65536
    for start in range(0, tokens, chunk):
        end = min(start + chunk, tokens)
        ref = _ref(contexts[start:end], mult, vocab_sizes, offsets, EOS)
        assert torch.equal(out[start:end], ref)
