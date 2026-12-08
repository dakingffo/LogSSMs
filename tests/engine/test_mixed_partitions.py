from itertools import combinations_with_replacement, permutations
from types import SimpleNamespace

import pytest

from logssms.cache.config import LogStateCacheConfig, NaiveCacheConfig, RadixCacheConfig
from logssms.engine.mixed_graph import MixedGraphRunner
from logssms.scheduler.prefill import PrefillAdder
from logssms.utils.mixed import (
    full_prefill_buckets, halving_partitions, max_next_prefill_capacity,
    prefill_buckets, select_prefill_partition,
)


@pytest.mark.parametrize("budget,step", [(128, 16), (160, 32), (448, 64), (896, 128)])
def test_aligned_halving_partitions(budget, step):
    parts = halving_partitions(budget, step)
    assert parts == tuple(sorted(set(parts)))
    assert (budget,) in parts
    assert (step,) * (budget // step) in parts
    assert all(sum(p) == budget and all(n % step == 0 for n in p) for p in parts)
    assert all(tuple(sorted(p, reverse=True)) == p for p in parts)


def test_aligned_halving_combines_asymmetric_and_independent_splits():
    parts = halving_partitions(896, 128)
    assert (512, 384) in parts
    assert (384, 256, 256) in parts
    assert (512, 256, 128) in parts
    assert (256, 256, 128, 128, 128) in parts
    assert len(prefill_buckets(128, 16)) == 17


def test_full_prefill_bucket_schedule():
    parts = full_prefill_buckets(8192, 16)
    assert parts == full_prefill_buckets(2048, 16)
    assert len(parts) == 152
    lower = full_prefill_buckets(1024, 16)
    assert len(lower) == 118
    assert parts[:len(lower)] == lower
    assert {sum(p) for p in parts[len(lower):]} == {1280, 1536, 1792, 2048}
    assert parts == tuple(sorted(set(parts), key=lambda p: (sum(p), len(p), p)))
    assert (16, 16) in parts and (16, 16) not in full_prefill_buckets(2048, 32)
    assert (512, 384) in parts
    assert (1024,) in parts
    assert (1536,) in parts and (768, 768) in parts
    assert (1792,) in parts and (1024, 768) in parts
    assert (2048,) in parts and (1024, 1024) in parts
    for granularity in (16, 32, 64):
        for part in full_prefill_buckets(2048, granularity):
            budget = sum(part)
            if budget > 32:
                step = max(granularity,
                           32 if budget <= 256 else 64 if budget <= 512 else 128 if budget <= 1024 else 256)
                assert all(cap % step == 0 for cap in part)
            assert part == tuple(sorted(part, reverse=True))


def test_next_capacity_matches_brute_force_over_all_assignments():
    for partition in prefill_buckets(8, 2):
        for count in range(len(partition) + 1):
            for lengths in combinations_with_replacement(range(1, 6), count):
                desc = tuple(reversed(lengths))
                possible = [
                    n for n in range(1, partition[0] + 1)
                    if len(desc) < len(partition) and any(
                        all(x <= cap for x, cap in zip(order, partition))
                        for order in permutations((*desc, n))
                    )
                ]
                assert max_next_prefill_capacity(partition, desc) == max(possible, default=0)


@pytest.mark.parametrize("cache_config,expected", [
    (LogStateCacheConfig(granularity=16), 80),
    (LogStateCacheConfig(granularity=32), 37),
    (LogStateCacheConfig(granularity=64), 17),
    (NaiveCacheConfig(page_size=64), 17),
    (NaiveCacheConfig(page_size=128), 17),
    (NaiveCacheConfig(page_size=256), 17),
    (RadixCacheConfig(page_size=64), 17),
    (RadixCacheConfig(page_size=128), 17),
    (RadixCacheConfig(page_size=256), 17),
])
@pytest.mark.parametrize("maximum", [16, 24, 32])
def test_graph_enumeration(monkeypatch, cache_config, expected, maximum):
    from contextlib import nullcontext
    import torch
    made = []
    def capture(self, engine, size, partition):
        made.append((size, partition))
        tokens = sum(partition) + size - len(partition)
        return SimpleNamespace(
            input_ids=torch.zeros(tokens, dtype=torch.int32),
            positions=torch.zeros(tokens, dtype=torch.int32),
            out_loc=torch.zeros(tokens, dtype=torch.int32),
            sample_indices=torch.zeros(size, dtype=torch.int64),
        )
    monkeypatch.setattr(MixedGraphRunner, "_capture_batch", capture)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: SimpleNamespace(pool=lambda: None))
    pool = (42, 1)
    pools = []
    def graph(_graph, *, pool, stream):
        pools.append(pool)
        return nullcontext()
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr("logssms.engine.mixed_graph.logger.info_rank0", lambda _: None)
    engine = SimpleNamespace(
        config=SimpleNamespace(mixed_prefill_tokens=128, cache_config=cache_config,
                               max_running_req=maximum, scheduling_policy="mixed"),
        decode_graph_runner=SimpleNamespace(max_graph_bs=maximum, pool=pool),
        prefill_graph_runner=SimpleNamespace(pool=pool),
        attn_backend=SimpleNamespace(make_mixed_capture=lambda *a: None),
        model=SimpleNamespace(forward=lambda: torch.ones(current.sample_indices.numel(), 4)),
        max_seq_len=1024, stream=None,
    )
    def forward_batch(batch):
        nonlocal current
        current = batch
        return nullcontext()

    current = None
    engine.ctx = SimpleNamespace(forward_batch=forward_batch)
    logits_buf = torch.empty(maximum, 4)
    runner = MixedGraphRunner(engine, logits_buf)
    assert runner.pool == pool and all(handle == pool for handle in pools)
    assert runner.logits_buf is logits_buf
    assert not hasattr(next(iter(runner.graphs.values())), "logits")
    if maximum == 32:
        assert len(runner.graphs) == expected
    assert all(size > len(p) for size, p in made)
    assert {p for s,p in made if s == 2} == {
        p for p in prefill_buckets(128, cache_config.prefill_alignment) if len(p) == 1
    }
    assert set(runner.graphs) == set(made)
    assert runner.sizes == {16:[2,4,8,16], 24:[2,4,8,16,24], 32:[2,4,8,16,24,32]}[maximum]
    assert all(size <= maximum for size,_ in made)
    if maximum >= 24:
        assert runner.padded_size(17) == runner.padded_size(24) == 24
        assert {24-len(p) for s,p in made if s == 24} == set(
            24 - len(p) for p in runner.buckets
        )
    if maximum == 32:
        assert runner.padded_size(25) == 32
    for _, partition in made:
        assert runner.partition(partition) == partition


@pytest.mark.parametrize("budget,alignment,capacities", [
    (128, 16, [16, 32, 64, 128]),
    (128, 32, [32, 64, 128]),
    (128, 64, [64, 128]),
    (160, 32, [32, 64, 160]),
    (32, 32, [32]),
    (96, 32, [32, 96]),
    (192, 32, [32, 96, 192]),
])
def test_prefill_bucket_capacities(budget, alignment, capacities):
    buckets = prefill_buckets(budget, alignment)
    assert sorted({sum(p) for p in buckets}) == capacities
    assert len(buckets) == len(set(buckets))
    for capacity in capacities:
        assert {p for p in buckets if sum(p) == capacity} == set(halving_partitions(capacity, alignment))


@pytest.mark.parametrize("alignment,lengths,expected", [
    (32, [1], (32,)), (32, [32], (32,)), (32, [33], (64,)),
    (32, [65], (128,)), (32, [20,20], (32,32)),
    (32, [60,20], (64,64)), (32, [20,60], (64,64)),
    (32, [20,20,20], (64,32,32)), (32, [32]*4, (32,)*4),
    (16, [1], (16,)), (16, [1,1], (16,16)),
    (16, [30,10,10], (32,16,16)),
    (64, [1], (64,)), (64, [1,1], (64,64)),
])
def test_select_smallest_bucket_for_any_order(alignment, lengths, expected):
    runner = MixedGraphRunner.__new__(MixedGraphRunner)
    runner.buckets = prefill_buckets(128, alignment)
    runner.admission_buckets = runner.buckets
    runner.sizes = [2,4,8,16,32]
    partition = runner.partition(lengths)
    assert partition == expected
    assert all(runner.partition(order) == expected for order in permutations(lengths))
    assert runner.partition([129]) is None
    batch = SimpleNamespace(is_mixed=True, hidden_captor=None, size=len(lengths)+1,
                            prefill_partition=(),
                            prefill_reqs=[SimpleNamespace(extend_len=n) for n in lengths],
                            decode_reqs=[object()])
    key = runner._graph_key(batch)
    runner.graphs = {key: object()}
    assert runner.can_use_cuda_graph(batch)
    batch.prefill_partition = partition
    assert runner._graph_key(batch) == key
    assert key[0] >= len(partition) + 1


@pytest.mark.parametrize("lengths,expected", [
    ([32,32,32,32], [32,32,32,32]),
    ([64,32,32], [64,32,32]),
    ([32,96], [32,64]),
    ([100,1,1], [100]),
    ([1,100,1], [1,64,1]),
    ([16,64,16], [16,64,16]),
    ([32,16,64], [32,16,64]),
])
def test_fcfs_chunk_limits_do_not_skip_or_reorder(lengths, expected):
    adder = PrefillAdder(8192, None, None, mixed_token_budget=128,
                        mixed_partitions=prefill_buckets(128,32))
    admitted = []
    for n in lengths:
        adder._select_budget(n)
        chunk = min(n, adder._chunk_budget(n))
        if not chunk:
            break
        admitted.append(chunk)
        adder._mixed_lengths.append(chunk)
        adder.token_budget -= chunk
    assert admitted == expected
