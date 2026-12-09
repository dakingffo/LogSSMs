"""Engine-independent client-observed metrics for AR token-ID streams."""
from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path
from typing import Any

from experiment.utils.serving_client import summarize_response_cache


def parse_int_list(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def save_json(path: str | Path, data: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _stats(values: list[float], scale: float = 1000.0) -> list[float]:
    if not values:
        return [0.0] * 5
    ordered = sorted(values)
    return [
        scale * sum(values) / len(values),
        *(scale * ordered[min(len(ordered) - 1, int(len(ordered) * p))]
          for p in (0.5, 0.9, 0.99)),
        scale * ordered[-1],
    ]


def summarize(
    tics_all      : list[list[float]],
    input_lengths : list[int],
    output_lengths: list[int],
    *,
    ignore_eos    : bool = True,
) -> dict:
    if not tics_all:
        raise ValueError("Cannot summarize an empty request set")
    # Tics are normalized by the API adapter: start, one per generated token,
    # finish, DONE. The token count comes from actual IDs, not SSE chunk count.
    actual = [len(tics) - 3 for tics in tics_all]
    requested = sum(output_lengths)
    out_tokens = sum(actual)
    start = min(tics[0] for tics in tics_all)
    end = max(tics[-1] for tics in tics_all)
    duration = end - start
    ttft = [
        tics[1] - tics[0] for tics, count in zip(tics_all, actual, strict=True)
        if count > 0
    ]
    e2e = [tics[-1] - tics[0] for tics in tics_all]
    tpot = [
        (tics[-1] - tics[1]) / (count - 1) if count > 1 else 0.0
        for tics, count in zip(tics_all, actual, strict=True)
        if ignore_eos or count > 1
    ]
    output_rate = out_tokens / duration if duration > 0 else 0.0
    return {
        "n": len(tics_all),
        "ignore_eos": ignore_eos,
        "in_tokens": sum(input_lengths),
        "requested_out": requested,
        "early_stops": sum(
            count < length
            for count, length in zip(actual, output_lengths, strict=True)
        ),
        "out_tokens": out_tokens,
        "duration_s": duration,
        "prefill_tok_per_s": sum(input_lengths) / max(ttft) if ttft and max(ttft) > 0 else 0.0,
        "output_tok_per_s": output_rate,
        "decode_tok_per_s": output_rate,
        "req_per_s": len(tics_all) / duration if duration > 0 else 0.0,
        "ttft_ms": _stats(ttft),
        "tpot_ms": _stats(tpot),
        "ttft_requests": len(ttft),
        "tpot_requests": len(tpot),
        "e2e_s": _stats(e2e, scale=1.0),
        "rounds": 0,
        "avg_accept": 0.0,
        "is_mtp": False,
        "chunks_ok": (
            actual == output_lengths if ignore_eos else
            all(0 <= count <= length for count, length in zip(actual, output_lengths, strict=True))
        ),
    }


def _steady_state_window(
    records: list[dict], cutoff_quantile: float = 0.5,
) -> tuple[float, float]:
    """Find the non-tail window while at least (1 - q) of the streams remain active."""
    stream_ends: dict[Any, float] = {}
    window_start = min(record["tics"][0] for record in records)
    for record in records:
        key = record.get("tree_id")
        if key is None:
            key = record.get("session_id")
        if key is None:
            key = record["uid"]
        end = record["tics"][-1]
        prev = stream_ends.get(key)
        if prev is None or end > prev:
            stream_ends[key] = end
    ordered_ends = sorted(stream_ends.values())
    if len(ordered_ends) <= 1:
        window_end = ordered_ends[0]
    else:
        idx = min(len(ordered_ends) - 1, max(0, int((len(ordered_ends) - 1) * cutoff_quantile)))
        window_end = ordered_ends[idx]
    return window_start, window_end


def _steady_state_throughput(
    records: list[dict], cutoff_quantile: float = 0.5,
) -> tuple[float, float, int]:
    window_start, window_end = _steady_state_window(records, cutoff_quantile)
    duration = window_end - window_start
    steady_tokens = sum(
        1 for record in records for ts in record["tics"][1:-2]
        if window_start <= ts <= window_end
    )
    rate = steady_tokens / duration if duration > 0 else 0.0
    return rate, duration, steady_tokens


def summarize_requests(
    records: list[dict], output_len: int, api: str, *, ignore_eos: bool,
    verified_prefixes: bool = False,
) -> dict:
    """Summarize closed-loop requests using token arrays or replay-verified prefix lengths."""
    by_uid = {record["uid"]: record for record in records}
    cache = summarize_response_cache([{"turns": records}], api)
    continuations = 0
    continued_hits = 0
    generated_hits = 0
    for record in records:
        if verified_prefixes and (not record.get("prefix_exact") or not (
            0 <= record["expected_reusable_len"] <= record["actual_parent_prefix_len"]
            <= record["prompt_len"]
        )):
            raise ValueError(f"{record['uid']}: broken shared token prefix")
        if record["parent"] is None:
            continue
        parent = by_uid[record["parent"]]
        if verified_prefixes:
            shared_len = record["expected_reusable_len"]
            parent_prompt_len = parent["prompt_len"]
            if record["actual_parent_prefix_len"] > parent_prompt_len + parent["output_len"]:
                raise ValueError(f"{record['uid']}: broken shared token prefix")
            if shared_len == 0:
                continue
        else:
            parent_prompt = parent["prompt_token_ids"]
            parent_prompt_len = len(parent_prompt)
            shared = parent_prompt + parent["generated_token_ids"]
            shared_len = len(shared)
            prompt = record["prompt_token_ids"]
            if (
                prompt[:shared_len] != shared
                or shared_len != record["expected_reusable_len"]
                or len(prompt) <= shared_len
            ):
                raise ValueError(f"{record['uid']}: broken shared token prefix")
        continuations += 1
        if cache is not None:
            cached = min(record["cached_tokens"], shared_len)
            continued_hits += cached > 0
            generated_hits += max(0, cached - parent_prompt_len)

    tics_all = [record["tics"] for record in records]
    input_lengths = (
        [record["prompt_len"] for record in records] if verified_prefixes
        else [len(record["prompt_token_ids"]) for record in records]
    )
    output_lengths = (
        [record["output_len"] for record in records] if verified_prefixes
        else [output_len] * len(records)
    )
    stats = summarize(
        tics_all, input_lengths, output_lengths, ignore_eos=ignore_eos,
    )
    if not stats["chunks_ok"]:
        raise ValueError("Unexpected stream token counts")
    del stats["prefill_tok_per_s"]
    if cache is not None:
        total_cached = sum(record["cached_tokens"] for record in records)
        cache.update(
            total_cached_tokens=total_cached,
            overall_hit_fraction=total_cached / stats["in_tokens"],
            continuations_with_hits=continued_hits,
            cached_generated_prefix_tokens=generated_hits,
        )
    intervals = [
        later - earlier for tics in tics_all
        for earlier, later in zip(tics[1:-3], tics[2:-2], strict=True)
    ]
    steady_rate, steady_window_s, steady_out_tokens = _steady_state_throughput(records)
    raw_output_rate = stats["output_tok_per_s"]
    stats.update(
        output_tok_per_s=steady_rate,
        decode_tok_per_s=steady_rate,
        raw_output_tok_per_s=raw_output_rate,
        steady_window_s=steady_window_s,
        steady_out_tokens=steady_out_tokens,
        steady_cutoff_quantile=0.5,
        cache=cache, exact_continuations=continuations,
        single_token_responses=sum(len(tics) == 4 for tics in tics_all),
        empty_responses=sum(len(tics) == 3 for tics in tics_all),
        itl_ms=_stats(intervals), itl_samples=len(intervals),
    )
    token_fields = (
        ("prompt_sha256", "generated_sha256") if verified_prefixes
        else ("prompt_token_ids", "generated_token_ids")
    )
    for label, field in zip(("input", "output"), token_fields, strict=True):
        trace = [(record["uid"], record[field]) for record in records]
        stats[f"{label}_trace_sha256"] = hashlib.sha256(
            json.dumps(trace, separators=(",", ":")).encode()
        ).hexdigest()
    return stats


def print_cache_stats(stats: dict) -> None:
    exact = stats["exact_continuations"]
    cache = stats["cache"]
    if cache is None:
        print(f"Verified token prefixes: {exact}. Admission cache counts unavailable.")
        return
    print(
        f"Verified token prefixes: {exact}. Admission hits on "
        f"{cache['continuations_with_hits']}/{exact} continuations."
    )
    print(
        f"Prefix token hit rate: {cache['overall_hit_fraction']:.2%}. "
        f"Reusable history hit rate: {cache['admitted_hit_fraction']:.2%}. "
        f"Cached tokens from prior generations: {cache['cached_generated_prefix_tokens']}."
    )


_AGENTIC_HIT_WINDOW = 64


def _agentic_hit_curve(records: list[dict]) -> list[float]:
    recent: deque[float | None] = deque(maxlen=_AGENTIC_HIT_WINDOW)
    curve = []
    for row in sorted(records, key=lambda row: row["tics"][0]):
        reusable = row["expected_reusable_len"]
        recent.append(min(row["cached_tokens"], reusable) / reusable if reusable else None)
        if len(recent) == _AGENTIC_HIT_WINDOW:
            ratios = [hit for hit in recent if hit is not None]
            curve.append(sum(ratios) / len(ratios) if ratios else float("nan"))
    return curve


def _agentic_goodput(
    records: list[dict], duration_s: float, ttft_slo_ms: float, tpot_slo_ms: float,
) -> float:
    passing = 0
    for row in records:
        ticks = row["tics"]
        output_length = len(ticks) - 3
        if output_length < 1:
            continue
        ttft_ms = (ticks[1] - ticks[0]) * 1000.0
        tpot_ms = (ticks[-3] - ticks[1]) * 1000.0 / (output_length - 1) if output_length > 1 else 0.0
        passing += ttft_ms <= ttft_slo_ms and tpot_ms <= tpot_slo_ms
    return passing / duration_s


_SUMMARY_ENGINE_ORDER = ("logssms", "logstate", "marconi", "flashstates", "vllm", "sglang")
_SUMMARY_ENGINE_STYLES = {
    "logssms": ("LogSSMs", "#1B4F72", ""),
    "logstate": ("LogSSMs", "#1B4F72", ""),
    "marconi": ("MARCONI", "#6C5B7B", "///"),
    "flashstates": ("FlashStates", "#A9325A", "\\\\\\"),
    "vllm": ("vLLM", "#C06C2B", "xxx"),
    "sglang": ("SGLang", "#1E7E6C", "..."),
}


def _quantile(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(len(sorted_vals) * q))]


def _window_output_counts(
    records: list[dict], window_start: float, window_end: float,
    slo_limits_ms: tuple[tuple[float, float], ...],
) -> tuple[int, list[int]]:
    """Count windowed tokens under each SLO, waiving TTFT during cold start."""
    total_tokens = 0
    slo_tokens = [0] * len(slo_limits_ms)
    for record in records:
        tics = record["tics"]
        output_tics = tics[1:-2]
        window_tokens = sum(window_start <= ts <= window_end for ts in output_tics)
        if not window_tokens:
            continue
        total_tokens += window_tokens
        cold_start = tics[0] < window_start
        ttft_ms = (output_tics[0] - tics[0]) * 1000.0
        tpot_ms = (
            (output_tics[-1] - output_tics[0]) * 1000.0 / (len(output_tics) - 1)
            if len(output_tics) > 1 else 0.0
        )
        for i, (ttft_slo_ms, tpot_slo_ms) in enumerate(slo_limits_ms):
            if tpot_ms <= tpot_slo_ms and (cold_start or ttft_ms <= ttft_slo_ms):
                slo_tokens[i] += window_tokens
    return total_tokens, slo_tokens
