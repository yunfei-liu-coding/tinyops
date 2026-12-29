"""Tests for the GPU LRU expert cache ops (moe_cache_remap / moe_cache_fill)."""
from __future__ import annotations

import pytest
import torch

import tinyops

CUDA_AVAILABLE = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def _init_cache(experts: int, slots: int, device: torch.device):
    expert_slot = torch.full((experts,), -1, dtype=torch.int32, device=device)
    expert_slot[:slots] = torch.arange(slots, dtype=torch.int32, device=device)
    slot_expert = torch.arange(slots, dtype=torch.int32, device=device)
    slot_stamp = torch.zeros(slots, dtype=torch.int32, device=device)
    ctl = torch.tensor([0, slots, 0, 0], dtype=torch.int32, device=device)
    job_expert = torch.zeros(slots, dtype=torch.int32, device=device)
    job_slot = torch.zeros(slots, dtype=torch.int32, device=device)
    stats = torch.zeros(2, dtype=torch.int64, device=device)
    return expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64], ids=str)
def test_moe_cache_remap_lru(dtype):
    device = torch.device("cuda:0")
    experts, slots = 8, 4
    state = _init_cache(experts, slots, device)
    expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats = state

    def remap(ids):
        return tinyops.moe_cache_remap(
            torch.tensor(ids, dtype=dtype, device=device),
            expert_slot,
            slot_expert,
            slot_stamp,
            ctl,
            job_expert,
            job_slot,
            stats,
        ).tolist()

    # All hits, duplicate ids count as one unique hit.
    assert remap([0, 1, 0, 1]) == [0, 1, 0, 1]
    assert int(ctl[2]) == 0
    assert stats.tolist() == [2, 0]
    assert slot_stamp.tolist() == [1, 1, 0, 0]

    # Two misses evict the least-recently-used slots (0 and 1) and fetch 4, 5.
    out = remap([4, 5, 2, 3])
    assert int(ctl[2]) == 2
    assert sorted([int(job_expert[0]), int(job_expert[1])]) == [4, 5]
    assert sorted([int(job_slot[0]), int(job_slot[1])]) == [0, 1]
    assert sorted(out[:2]) == [0, 1] and out[2:] == [2, 3]
    assert stats.tolist() == [4, 2]
    assert int(expert_slot[4]) in (0, 1) and int(expert_slot[5]) in (0, 1)
    assert int(expert_slot[0]) == -1 and int(expert_slot[1]) == -1
    assert sorted(int(slot_expert[s]) for s in (0, 1)) == [4, 5]

    # Repeating the same expert hits a single slot.
    slot4 = int(expert_slot[4])
    assert remap([4, 4, 4, 4]) == [slot4] * 4
    assert int(ctl[2]) == 0
    assert stats.tolist() == [5, 2]

    # Empty batch is allowed.
    assert remap([]) == []


@requires_cuda
def test_moe_cache_remap_validation():
    device = torch.device("cuda:0")
    state = _init_cache(4, 2, device)
    expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats = state
    ids = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    with pytest.raises(RuntimeError, match="exceeds slots"):
        tinyops.moe_cache_remap(
            ids, expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats
        )
    with pytest.raises(RuntimeError, match="ids must be 1-D"):
        tinyops.moe_cache_remap(
            ids[:2].view(1, 2),
            expert_slot,
            slot_expert,
            slot_stamp,
            ctl,
            job_expert,
            job_slot,
            stats,
        )
    with pytest.raises(RuntimeError, match="slot_stamp size mismatch"):
        tinyops.moe_cache_remap(
            ids[:2], expert_slot, slot_expert, slot_stamp[:1], ctl, job_expert, job_slot, stats
        )


def _make_fill_tensors(device: torch.device, seed: int = 0):
    torch.manual_seed(seed)
    experts, slots, hidden, inter = 4, 2, 32, 16
    gu_words = 2 * inter // 8
    dn_words = hidden // 8
    host_gu_qw = torch.randint(-100, 100, (experts, hidden, gu_words), dtype=torch.int32).pin_memory()
    host_gu_sc = torch.rand(experts, 2 * inter, dtype=torch.float32).pin_memory()
    host_dn_qw = torch.randint(-100, 100, (experts, inter, dn_words), dtype=torch.int32).pin_memory()
    host_dn_sc = torch.rand(experts, hidden, dtype=torch.float32).pin_memory()
    gpu_gu_qw = torch.zeros(slots, hidden, gu_words, dtype=torch.int32, device=device)
    gpu_gu_sc = torch.zeros(slots, 1, 2 * inter, dtype=torch.float32, device=device)
    gpu_dn_qw = torch.zeros(slots, inter, dn_words, dtype=torch.int32, device=device)
    gpu_dn_sc = torch.zeros(slots, 1, hidden, dtype=torch.float32, device=device)
    return (
        host_gu_qw,
        host_gu_sc,
        host_dn_qw,
        host_dn_sc,
        gpu_gu_qw,
        gpu_gu_sc,
        gpu_dn_qw,
        gpu_dn_sc,
    )


@requires_cuda
def test_moe_cache_fill_pinned_host():
    device = torch.device("cuda:0")
    (
        host_gu_qw,
        host_gu_sc,
        host_dn_qw,
        host_dn_sc,
        gpu_gu_qw,
        gpu_gu_sc,
        gpu_dn_qw,
        gpu_dn_sc,
    ) = _make_fill_tensors(device)
    state = _init_cache(4, 2, device)
    expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats = state
    ids = torch.tensor([2, 3], dtype=torch.int32, device=device)
    out = tinyops.moe_cache_remap(
        ids, expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats
    )
    tinyops.moe_cache_fill(
        host_gu_qw,
        host_gu_sc,
        host_dn_qw,
        host_dn_sc,
        gpu_gu_qw,
        gpu_gu_sc,
        gpu_dn_qw,
        gpu_dn_sc,
        job_expert,
        job_slot,
        ctl,
    )
    torch.cuda.synchronize()
    for index, expert in enumerate((2, 3)):
        slot = int(out[index])
        assert torch.equal(gpu_gu_qw[slot].cpu(), host_gu_qw[expert])
        assert torch.equal(gpu_gu_sc[slot, 0].cpu(), host_gu_sc[expert])
        assert torch.equal(gpu_dn_qw[slot].cpu(), host_dn_qw[expert])
        assert torch.equal(gpu_dn_sc[slot, 0].cpu(), host_dn_sc[expert])


@requires_cuda
def test_moe_cache_cuda_graph_capture_replay():
    device = torch.device("cuda:0")
    (
        host_gu_qw,
        host_gu_sc,
        host_dn_qw,
        host_dn_sc,
        gpu_gu_qw,
        gpu_gu_sc,
        gpu_dn_qw,
        gpu_dn_sc,
    ) = _make_fill_tensors(device, seed=1)
    state = _init_cache(4, 2, device)
    expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats = state
    ids = torch.zeros(2, dtype=torch.int32, device=device)

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(2):
            out = tinyops.moe_cache_remap(
                ids, expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats
            )
            tinyops.moe_cache_fill(
                host_gu_qw,
                host_gu_sc,
                host_dn_qw,
                host_dn_sc,
                gpu_gu_qw,
                gpu_gu_sc,
                gpu_dn_qw,
                gpu_dn_sc,
                job_expert,
                job_slot,
                ctl,
            )
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)

    # Reset cache state, then capture a fixed graph reading a persistent ids buffer.
    expert_slot.fill_(-1)
    expert_slot[:2] = torch.arange(2, dtype=torch.int32, device=device)
    slot_expert.copy_(torch.arange(2, dtype=torch.int32, device=device))
    slot_stamp.zero_()
    ctl.copy_(torch.tensor([0, 2, 0, 0], dtype=torch.int32, device=device))
    stats.zero_()
    ids.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured_out = tinyops.moe_cache_remap(
            ids, expert_slot, slot_expert, slot_stamp, ctl, job_expert, job_slot, stats
        )
        tinyops.moe_cache_fill(
            host_gu_qw,
            host_gu_sc,
            host_dn_qw,
            host_dn_sc,
            gpu_gu_qw,
            gpu_gu_sc,
            gpu_dn_qw,
            gpu_dn_sc,
            job_expert,
            job_slot,
            ctl,
        )
    torch.cuda.synchronize(device)

    for step, pair in enumerate(((2, 3), (3, 1), (0, 2))):
        ids.copy_(torch.tensor(pair, dtype=torch.int32, device=device))
        graph.replay()
        torch.cuda.synchronize(device)
        slots = captured_out.tolist()
        assert len(set(slots)) == 2
        for slot, expert in zip(slots, pair):
            assert torch.equal(gpu_gu_qw[slot].cpu(), host_gu_qw[expert])
            assert torch.equal(gpu_dn_sc[slot, 0].cpu(), host_dn_sc[expert])
        assert int(stats.sum()) > 0
