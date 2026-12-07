"""Select Agent trace sessions by historical reuse and concurrent branching."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from contextlib import closing
from itertools import pairwise
from math import isfinite
from pathlib import Path

from datasets.parser import iter_agent_replay_sessions, resolve_replay_history_path


def _shared_blocks(left, right) -> int:
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


def _session_scores(records: list[dict]) -> dict:
    prompts = [tuple(record["prompt_token_ids"].blocks) for record in records]
    block_size = records[0]["prompt_token_ids"].block_size
    starts = [record["t"] for record in records]
    durations = [record.get("api_time") for record in records]
    ends = [start + duration if duration is not None and isfinite(duration) and duration > 0 else None
            for start, duration in zip(starts, durations)]
    order = sorted(range(len(prompts)), key=prompts.__getitem__)
    adjacent = [_shared_blocks(prompts[a], prompts[b]) for a, b in pairwise(order)]
    longest = [0] * len(records)
    rollback = [0.0] * len(records)
    branching = set()
    for rank, index in enumerate(order):
        shared = len(prompts[index])
        for other_rank in range(rank + 1, len(order)):
            # In lexicographic order a pair shares the minimum of its adjacent prefixes.
            shared = min(shared, adjacent[other_rank - 1])
            if not shared:
                break
            other = order[other_rank]
            j, i = min(index, other), max(index, other)
            end = ends[j]
            if end is None:
                continue
            previous_blocks = len(prompts[j])
            if end <= starts[i]:
                # A shorter common prefix establishes rollback inside the previous prompt.
                # A whole-prompt match leaves the continuation beyond it unobserved.
                length = previous_blocks * block_size + records[j]["output_cap"]
                depth = (length - shared * block_size) / length if shared < previous_blocks else 0.0
                if shared > longest[i] or (shared == longest[i] and depth < rollback[i]):
                    longest[i], rollback[i] = shared, depth
            elif ends[i] is not None and shared < min(len(prompts[i]), previous_blocks):
                branching.update((i, j))
    unique_blocks = sum(map(len, prompts)) - sum(adjacent)
    return {
        "session_id": records[0]["tree_id"],
        "requests": len(records),
        "deep_revisit_score": sum(rollback) / len(records),
        "concurrent_branch_score": len(branching) / len(records),
        "unique_prompt_tokens": unique_blocks * block_size,
    }


def sample_agentic_sessions(source: str | Path, *, count: int, max_context: int) -> dict:
    """Return a reproducible session manifest in dataset order."""
    if count < 1:
        raise ValueError("The number of sessions must be positive")
    path = resolve_replay_history_path(source)
    with closing(iter_agent_replay_sessions(path, max_context=max_context)) as sessions:
        scores = [_session_scores(records) for records in sessions]
    if len(scores) < count:
        raise ValueError(f"Requested {count} sessions, found {len(scores)} within the context limit")

    for field in ("deep_revisit", "concurrent_branch"):
        name = f"{field}_score"
        values = sorted(row[name] for row in scores)
        for row in scores:
            value = row[name]
            row[f"{field}_percentile"] = (bisect_left(values, value) + bisect_right(values, value)) / (2 * len(values))

    ranked = sorted(scores, key=lambda row: (
        -min(row["deep_revisit_percentile"], row["concurrent_branch_percentile"]),
        -max(row["deep_revisit_percentile"], row["concurrent_branch_percentile"]),
        row["session_id"],
    ))
    ranks = {row["session_id"]: rank for rank, row in enumerate(ranked[:count], 1)}
    selected = [dict(row, rank=ranks[row["session_id"]]) for row in scores if row["session_id"] in ranks]
    return {
        "strategy": "branch_reuse_percentile",
        "max_context": max_context,
        "eligible_sessions": len(scores),
        "sessions": selected,
        "session_ids": [row["session_id"] for row in selected],
    }
