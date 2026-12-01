"""Extract serving Decode and scheduler latency from a completed OASST run."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

DEFAULT_OUT = Path("experiment/microbenchmark/results")
PHASES = ("prefill", "decode", "mixed", "verify")
DECODE_PREPARE_STAGES = (
    "graph_copy_inputs", "graph_attention_metadata", "graph_linear_metadata",
)


def warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def percentiles(values: list[float]) -> dict:
    tails = quantiles(values, n=100, method="inclusive") if len(values) > 1 else None
    return {
        "count": len(values),
        "p50": median(values) if values else None,
        "p95": tails[94] if tails else next(iter(values), None),
        "p99": tails[98] if tails else next(iter(values), None),
    }


def read_history(run_dir: Path) -> tuple[list[dict], list[str]]:
    paths = sorted(run_dir.glob("history-*.json"))
    canonical = run_dir / "history.json"
    if canonical.is_file():
        paths = [canonical]
    records = []
    for path in paths:
        payload = load_json(path)
        records.extend(payload["requests"] if isinstance(payload, dict) else payload)
    if not records:
        raise ValueError("Expected measured requests in history.json or history-*.json")
    return records, [path.name for path in paths]


def audit_prefixes(records: list[dict]) -> dict:
    by_uid = {row["uid"]: row for row in records}
    if len(by_uid) != len(records):
        raise ValueError("History contains duplicate request IDs")
    continuations = observed = hits = reusable = hit_tokens = generated_hits = 0
    for row in records:
        if row["parent"] is None:
            continue
        parent = by_uid[row["parent"]]
        shared = parent["prompt_token_ids"] + parent["generated_token_ids"]
        prompt = row["prompt_token_ids"]
        if prompt[:len(shared)] != shared or len(prompt) <= len(shared) or row["expected_reusable_len"] != len(shared):
            raise ValueError(f"{row['uid']}: child prompt must extend the exact parent prompt and generated IDs")
        continuations += 1
        if "cached_tokens" in row and row["cached_tokens"] is not None:
            admitted = row["cached_tokens"]
            if not 0 <= admitted <= len(prompt):
                raise ValueError(f"{row['uid']}: invalid admitted cache count")
            observed += 1
            cached = min(admitted, len(shared))
            hits += cached > 0
            reusable += len(shared)
            hit_tokens += cached
            generated_hits += max(0, cached - len(parent["prompt_token_ids"]))
    verified = continuations > 0 and observed == continuations and generated_hits > 0
    if not verified:
        warn("Measured history lacks complete admission counts or a hit into parent-generated IDs; "
             "Decode results cannot establish performance under verified prefix reuse.")
    return {
        "construction": "child prompt = exact parent prompt + actual parent generated IDs + user suffix",
        "verified_reuse": verified,
        "exact_continuations": continuations,
        "continuations_with_cache_metadata": observed,
        "continuations_with_hits": hits,
        "observed_reusable_history_tokens": reusable,
        "cached_reusable_history_tokens": hit_tokens,
        "cached_generated_prefix_tokens": generated_hits,
        "observed_reusable_history_hit_fraction": hit_tokens / reusable if reusable else None,
    }


def measured_batch(sample: dict, tags: set[str]) -> bool:
    request_tags = sample.get("request_tags", [])
    return bool(request_tags) and all(tag in tags for tag in request_tags)


def valid_time(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def combined_time(stages: dict, names: tuple[str, ...], *, allow_partial: bool = False) -> float | None:
    values = [stages[name] for name in names if name in stages]
    if not values or (not allow_partial and len(values) != len(names)):
        return None
    return sum(values) if all(valid_time(value) for value in values) else None


def forward_gpu_stats(profile: dict, tags: set[str]) -> tuple[dict, list[dict]]:
    samples = defaultdict(list)
    decode_groups = defaultdict(list)
    forward = profile.get("engine_forward", {})

    for phase in ("prefill", "decode"):
        for sample in forward.get(f"{phase}_batches", []):
            if sample.get("phase") != phase or not measured_batch(sample, tags):
                continue
            total = sample.get("gpu_total_ms")
            if not valid_time(total):
                continue
            samples[f"{phase}.total"].append(total)
            if phase == "decode":
                graph_used = bool(sample.get("graph_used"))
                key = (sample["batch_size"], sample["padded_size"], graph_used)
                decode_groups[key].append(total)
                if graph_used:
                    stages = sample.get("gpu_stages_ms", {})
                    prepare = combined_time(stages, DECODE_PREPARE_STAGES)
                    if prepare is not None:
                        samples["decode.prepare"].append(prepare)
                    replay = stages.get("graph_replay")
                    if valid_time(replay):
                        samples["decode.graph_replay"].append(replay)
    return (
        {name: percentiles(values) for name, values in sorted(samples.items())},
        [dict(batch_size=size, padded_size=padded, graph_used=graph, **percentiles(values))
         for (size, padded, graph), values in sorted(decode_groups.items())],
    )


def scheduler_profile(run_dir: Path, report: dict) -> tuple[dict | None, str | None]:
    paths = {run_dir / name for name in report.get("profiles", [])}
    for pattern in ("profile*.json", "scheduler*.json", "profiles/*.json"):
        paths.update(run_dir.glob(pattern))
    candidates = []
    for path in sorted(paths):
        try:
            candidates.append((load_json(path), str(path)))
        except (OSError, ValueError) as exc:
            warn(f"Could not read scheduler profile {path}: {exc}")

    log_path = run_dir / "server.log"
    if log_path.is_file():
        log = log_path.read_text(encoding="utf-8", errors="replace")
        marker = "Scheduler profile:"
        offset = 0
        while (start := log.find(marker, offset)) >= 0:
            offset = start + len(marker)
            try:
                profile, _ = json.JSONDecoder().raw_decode(log[offset:].lstrip())
                candidates.append((profile, str(log_path)))
            except ValueError:
                warn(f"Incomplete scheduler profile in {log_path} at character {start}")

    candidates = [(profile, path) for profile, path in candidates
                  if isinstance(profile, dict) and isinstance(profile.get("schedule_profile"), dict)]
    if not candidates:
        warn("No scheduler profile found. Use LOGSSMS_PROFILE_SCHEDULER=1 to capture CPU timings.")
        return None, None
    # Snapshots are cumulative. Keep one latest snapshot from the primary rank if present.
    rank = min(profile.get("tp_rank", 0) for profile, _ in candidates)
    return max(
        ((profile, path) for profile, path in reversed(candidates) if profile.get("tp_rank", 0) == rank),
        key=lambda candidate: candidate[0].get("ar_forward_count", 0),
    )


def cpu_stats(profile: dict, tags: set[str]) -> dict:
    samples = defaultdict(list)

    def add(key: str, elapsed) -> None:
        if valid_time(elapsed):
            samples[key].append(1000 * elapsed)

    def add_requests(detail: dict) -> None:
        for req in detail.get("requests", []):
            if req.get("tag") in tags:
                add("request.match", combined_time(
                    req.get("exclusive_stages_ms", {}), ("match_req", "init_with_handle"),
                    allow_partial=True,
                ))

    schedule = profile["schedule_profile"]
    for detail in schedule.get("no_batch_samples", []):
        add_requests(detail)
    for phase in PHASES:
        for sample in profile.get(f"{phase}_prepare_batches", []):
            add_requests(sample.get("schedule_detail", {}))
        for sample in profile.get(f"{phase}_process_batches", []):
            if measured_batch(sample, tags):
                add("process.output", sample.get("ar_process_ms"))
        for sample in profile.get("engine_prepare", {}).get(f"{phase}_batches", []):
            if measured_batch(sample, tags):
                add("prepare.allocate_and_evict", combined_time(
                    sample.get("cpu_stages_ms", {}), ("allocate", "cache_prepare"),
                ))
    return {name: percentiles(values) for name, values in sorted(samples.items())}


def extract(run_dir: Path) -> dict:
    report = load_json(run_dir / "report.json")
    if report.get("status") != "complete":
        raise ValueError("report.json must identify a completed run")
    stats = report["stats"]
    records, histories = read_history(run_dir)
    if len(records) != stats["n"]:
        raise ValueError(f"History has {len(records)} requests, report has {stats['n']}")
    prefix = audit_prefixes(records)
    print(f"Prefix reuse: {json.dumps(prefix)}", flush=True)

    profile, source = scheduler_profile(run_dir, report)
    mixed_batches = None
    if profile is not None:
        mixed_batches = profile.get("phases", {}).get("mixed", {}).get("batches")
    if mixed_batches is None:
        warn("Run-level mixed batch count is unavailable. GPU extraction uses pure phases only.")
    gpu, decode_groups, cpu = {}, [], {}
    if profile is not None:
        tags = {row.get("tag") or row["uid"] for row in records}
        gpu, decode_groups = forward_gpu_stats(profile, tags)
        if not decode_groups:
            warn(f"No completed pure decode GPU samples in {source} matched the measured request tags")
        cpu = cpu_stats(profile, tags)
        if not cpu:
            warn(f"No CPU stage samples in {source} matched the measured request tags")
        if any(profile.get("dropped_batch_samples", {}).values()) or profile["schedule_profile"].get("dropped_no_batch_samples"):
            warn(f"{source} dropped older scheduler samples; CPU percentiles use retained samples only.")
        if any(phase.get("dropped_samples") for phase in profile.get("engine_forward", {}).get("phases", {}).values()):
            warn(f"{source} dropped older engine forward samples; GPU percentiles use retained samples only.")

    manifest_path = run_dir / "manifest.json"
    manifest = load_json(manifest_path) if manifest_path.is_file() else {}
    concurrency = stats["concurrency"]
    output_tokens = manifest.get("output_len", report.get("output_len"))
    if output_tokens is None and stats.get("requested_out", 0) % len(records) == 0:
        output_tokens = stats.get("requested_out", 0) // len(records) or None
    engine = report.get("engine", report.get("api"))
    if concurrency != 64 or output_tokens != 1024 or str(engine).lower() not in ("logstate", "logssms"):
        warn(f"Expected LogState at concurrency 64 and 1024 output tokens; found {engine}, "
             f"concurrency {concurrency}, output limit {output_tokens}.")
    return {
        "run_dir": str(run_dir),
        "history_files": histories,
        "engine": engine,
        "model": report.get("model"),
        "concurrency": concurrency,
        "mixed_batches": mixed_batches,
        "output_tokens_per_request_limit": output_tokens,
        "requests": len(records),
        "prefix_reuse": prefix,
        "report_cache": stats.get("cache"),
        "forward_gpu_ms": gpu,
        "decode_forward_by_batch": decode_groups,
        "scheduler_cpu_us": cpu,
        "scheduler_profile": {
            "source": source,
            "tp_rank": profile.get("tp_rank") if profile is not None else None,
            "flush_interval": profile.get("profile_flush_interval") if profile is not None else None,
            "dropped_batch_samples": profile.get("dropped_batch_samples", {}) if profile is not None else {},
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out-dir", default=DEFAULT_OUT, type=Path)
    args = parser.parse_args(argv)
    try:
        result = extract(args.run_dir)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "main_exp_overhead.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
