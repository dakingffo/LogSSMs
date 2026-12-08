from collections.abc import Sequence
from functools import cache
from itertools import product


PREFILL_GRAPH_MAX_TOKENS = 2048
PREFILL_HYBRID_PARTITION_MAX_TOKENS = 1024

_PREFILL_TIERS = ((64, 256, 32), (320, 512, 64), (640, 1024, 128), (1280, PREFILL_GRAPH_MAX_TOKENS, 256))


def prefill_token_buckets(max_tokens: int, *, min_tokens: int = 1) -> list[int]:
    limit = min(max_tokens, PREFILL_GRAPH_MAX_TOKENS)
    buckets = [n for n in (1, 2, 4, 8, 16, 32) if n <= limit]
    for start, end, step in _PREFILL_TIERS:
        buckets.extend(range(start, min(end, limit) + 1, step))
    if buckets and buckets[-1] != limit:
        buckets.append(limit)
    return [n for n in buckets if n >= min_tokens]


@cache
def halving_partitions(budget: int, step: int) -> tuple[tuple[int, ...], ...]:
    if budget <= 0 or step <= 0:
        raise ValueError("partition budget and alignment must be positive")
    half = budget // (2 * step) * step
    if half < step:
        return ((budget,),)
    return tuple(sorted({
        (budget,),
        *(tuple(sorted(left + right, reverse=True)) for left, right in product(
            halving_partitions(budget - half, step), halving_partitions(half, step),
        )),
    }))


def _ordered_buckets(partitions) -> tuple[tuple[int, ...], ...]:
    return tuple(sorted(set(partitions), key=lambda p: (sum(p), len(p), p)))


@cache
def prefill_buckets(budget: int, granularity: int) -> tuple[tuple[int, ...], ...]:
    if budget <= 0 or granularity <= 0 or budget % granularity:
        raise ValueError("mixed budget must be a positive multiple of prefill alignment")
    result = []
    units = budget // granularity
    while units:
        result.extend(halving_partitions(units * granularity, granularity))
        units //= 2
    return _ordered_buckets(result)


@cache
def full_prefill_buckets(max_tokens: int, granularity: int = 16) -> tuple[tuple[int, ...], ...]:
    if granularity <= 0:
        raise ValueError("prefill alignment must be positive")
    limit = min(max_tokens, PREFILL_GRAPH_MAX_TOKENS)
    result = [(n,) for n in (1, 2, 4, 8, 16, 32) if n <= limit]
    if limit >= 32 and granularity <= 16:
        result.append((16, 16))
    for start, end, base_step in _PREFILL_TIERS:
        step = max(base_step, granularity)
        aligned_start = (start + step - 1) // step * step
        for budget in range(aligned_start, min(end, limit) + 1, step):
            result.extend(halving_partitions(budget, step))
    return _ordered_buckets(result)


def select_prefill_partition(
    buckets: Sequence[tuple[int, ...]], lengths: Sequence[int],
) -> tuple[int, ...] | None:
    desc = tuple(sorted(lengths, reverse=True))
    return next((p for p in buckets if len(p) >= len(desc)
                 and all(n <= cap for n, cap in zip(desc, p))), None)


def max_next_prefill_capacity(partition: tuple[int, ...], sorted_desc_lengths: Sequence[int]) -> int:
    count = len(sorted_desc_lengths)
    if len(partition) <= count or any(n > cap for n, cap in zip(sorted_desc_lengths, partition)):
        return 0
    # Every request after the insertion point moves one slot to the right.
    for i in range(count - 1, -1, -1):
        if sorted_desc_lengths[i] > partition[i + 1]:
            return partition[i + 1]
    return partition[0]
