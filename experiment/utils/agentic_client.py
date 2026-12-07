"""Closed-loop token-ID replay for Agentic serving traces."""
from __future__ import annotations

import argparse
import asyncio
from bisect import bisect_right
import hashlib
import json
import math
import os
import sys
import time
from array import array
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from datasets.parser import BlockPrompt, load_replay_history, replay_history_prefix
from experiment.utils.metrics import print_cache_stats, save_json, summarize_requests
from experiment.utils.serving_client import API_CHOICES, stream_token_ids


_ROOT = Path(__file__).resolve().parents[2]
_TOKEN_SYNTHESIS = "shake256_block_codebook_v1"
_DISPATCH_POLICY = "sliding_sessions_trace_overlap"


def _ids_sha256(ids) -> str:
    packed = array("I", ids)
    if sys.byteorder != "little":
        packed.byteswap()
    return hashlib.sha256(packed).hexdigest()


class BlockTokenMapper:
    """Assign unique vocab-safe token tuples in trace order, before live dispatch."""

    def __init__(
        self, vocab_size: int, *, safe_min_id: int = 0, safe_margin: int = 0,
        special_ids=(), seed: int = 0,
    ):
        if safe_min_id < 0 or safe_margin < 0 or not safe_min_id < vocab_size - safe_margin:
            raise ValueError("Invalid vocabulary bounds")
        excluded = set(special_ids)
        self.safe_ids = tuple(
            token for token in range(safe_min_id, vocab_size - safe_margin)
            if token not in excluded
        )
        if not self.safe_ids:
            raise ValueError("Token synthesis requires at least one non-special token")
        self.seed = seed
        self.codes: dict[int, dict[tuple[str, int], int]] = {}
        self.used: dict[int, set[int]] = {}
        self._decode = lru_cache(maxsize=8192)(self._decode)

    def _decode(self, code: int, width: int) -> tuple[int, ...]:
        tokens = []
        for _ in range(width):
            code, digit = divmod(code, len(self.safe_ids))
            tokens.append(self.safe_ids[digit])
        return tuple(tokens)

    def register_prompt(self, tree_id: str, prompt: BlockPrompt) -> None:
        width = prompt.block_size
        codes = self.codes.setdefault(width, {})
        used = self.used.setdefault(width, set())
        capacity = len(self.safe_ids) ** width
        digest_size = (capacity.bit_length() + 7) // 8 + 8
        for base in prompt.blocks:
            key = (tree_id, base)
            if key in codes:
                continue
            if len(used) == capacity:
                raise ValueError(f"Too few safe token IDs for unique {width}-token blocks")
            identity = json.dumps((self.seed, tree_id, base, width), separators=(",", ":")).encode()
            code = int.from_bytes(hashlib.shake_256(identity).digest(digest_size), "little") % capacity
            # Resolve collisions on full blocks and retain only the compact codes.
            while code in used:
                code = (code + 1) % capacity
            codes[key] = code
            used.add(code)

    def suffix(self, tree_id: str, prompt: BlockPrompt, start: int) -> list[int]:
        width = prompt.block_size
        first, offset = divmod(start, width)
        codes = self.codes[width]
        tokens = []
        for base in prompt.blocks[first:]:
            block = self._decode(codes[tree_id, base], width)
            tokens.extend(block[offset:])
            offset = 0
        return tokens


def _live_prompt(
    record: dict, parent: dict | None, prior: tuple[list[int], list[int]] | None,
    mapper: BlockTokenMapper, *, freeinference: bool,
) -> tuple[list[int], int, int, int]:
    trace_prompt = record["prompt_token_ids"]
    if parent is None:
        return mapper.suffix(record["tree_id"], trace_prompt, 0), 0, 0, 0

    parent_prompt, parent_generated = prior
    shared = replay_history_prefix(record, parent)
    parent_len = len(parent_prompt)
    parent_full_len = parent_len + len(parent_generated)
    # FreeInference provides no output block IDs. A direct trace edge whose
    # whole parent prompt survives and has room for the output is a continuation.
    sequential = freeinference and shared == parent_len and len(trace_prompt) >= parent_full_len
    take = min(parent_full_len if sequential else shared, parent_full_len, len(trace_prompt))
    prefix = parent_prompt[:take]
    prefix.extend(parent_generated[:max(0, take - parent_len)])
    prompt = prefix + mapper.suffix(record["tree_id"], trace_prompt, take)

    # Audit the actual sent IDs, including any additional coincidental match.
    parent_full = parent_prompt + parent_generated
    if prompt[:take] != parent_full[:take] or len(prompt) != len(trace_prompt):
        raise ValueError(f"{record['uid']}: broken shared token prefix")
    actual = take
    while actual < min(len(prompt), parent_full_len) and prompt[actual] == parent_full[actual]:
        actual += 1
    return prompt, shared, take, actual


async def _gather(coroutines) -> None:
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def _group_sessions(requests: list[dict]) -> dict[str, list[dict]]:
    sessions: dict[str, list[dict]] = {}
    seen: set[str] = set()
    for record in requests:
        uid, tree_id, parent = record["uid"], record["tree_id"], record["parent"]
        if uid in seen:
            raise ValueError(f"Duplicate trace request {uid!r}")
        seen.add(uid)
        sessions.setdefault(tree_id, []).append(record)
    for records in sessions.values():
        positions = {record["uid"]: index for index, record in enumerate(records)}
        for index, record in enumerate(records):
            parent = record["parent"]
            if parent is not None and positions.get(parent, index) >= index:
                raise ValueError(f"{record['uid']}: parent must precede child in the same trace session")
    return sessions


def _build_trace_overlap_schedule(records: list[dict]) -> tuple[list[str], dict[str, int]]:
    ends: list[tuple[float, str]] = []
    for record in records:
        start = record.get("t")
        duration = record.get("api_time")
        if (start is None or duration is None or not math.isfinite(start)
                or not math.isfinite(duration) or duration <= 0):
            raise ValueError(f"{record['uid']}: trace overlap requires finite arrival times and positive api_time")
        ends.append((start + duration, record["uid"]))
    ends.sort()
    end_times = [end_time for end_time, _ in ends]
    end_order = [uid for _, uid in ends]
    required_prefix = {record["uid"]: bisect_right(end_times, record["t"]) for record in records}
    return end_order, required_prefix


async def run_point(
    base: str, model: str, requests: list[dict], *, api: str, mapper: BlockTokenMapper,
    concurrency: int, output_cap: int = 1024, max_seq_len: int = 262144,
    request_timeout: float = 600,
    freeinference: bool = False, save_token_ids: bool = False, history: list[dict] | None = None,
) -> tuple[dict, list[dict]]:
    import httpx

    if not requests or concurrency < 1:
        raise ValueError("Replay requires requests and positive concurrency limits")
    sessions = _group_sessions(requests)
    schedules = {session_id: _build_trace_overlap_schedule(records) for session_id, records in sessions.items()}
    for record in requests:
        mapper.register_prompt(record["tree_id"], record["prompt_token_ids"])
    pending = iter(sessions.items())
    history = [] if history is None else history
    active_sessions = peak_active_sessions = active_requests = peak_inflight = dispatch_count = 0
    session_peaks = {}

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=30, read=None, write=None, pool=None),
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=concurrency),
        trust_env=False,
    ) as client:
        async def run_session(session_id: str, records: list[dict]) -> None:
            nonlocal active_requests, peak_inflight, dispatch_count
            end_order, required_prefix = schedules[session_id]
            events = {record["uid"]: asyncio.Event() for record in records}
            prefix_events = [asyncio.Event() for _ in range(len(records) + 1)]
            prefix_events[0].set()
            finished_uids: set[str] = set()
            completed_prefix = 0
            by_uid = {record["uid"]: record for record in records}
            children = Counter(record["parent"] for record in records)
            live: dict[str, tuple[list[int], list[int]]] = {}
            finished_at: dict[str, float] = {}
            session_inflight = session_peak = 0

            async def execute(record: dict) -> None:
                nonlocal active_requests, peak_inflight, dispatch_count, session_inflight, session_peak, completed_prefix
                uid, parent = record["uid"], record["parent"]
                if parent is not None:
                    await events[parent].wait()
                req_prefix = required_prefix[uid]
                if req_prefix:
                    await prefix_events[req_prefix].wait()
                ready = time.perf_counter()
                prompt, shared, expected, actual = _live_prompt(
                    record, by_uid.get(parent), live.get(parent), mapper,
                    freeinference=freeinference,
                )
                if parent is not None:
                    children[parent] -= 1
                    if not children[parent]:
                        del live[parent]
                output_len = min(record["output_cap"], output_cap)
                if output_len < 1 or len(prompt) + output_len > max_seq_len:
                    raise ValueError(f"{uid}: invalid output cap or request exceeds --max-seq-len")

                dispatched = time.perf_counter()
                live_index = dispatch_count
                dispatch_count += 1
                session_inflight += 1
                active_requests += 1
                session_peak = max(session_peak, session_inflight)
                peak_inflight = max(peak_inflight, active_requests)
                try:
                    result = await asyncio.wait_for(stream_token_ids(
                        client, base, model, prompt, output_len, uid, api,
                        ignore_eos=True, cache_session_id=session_id,
                    ), timeout=request_timeout)
                finally:
                    session_inflight -= 1
                    active_requests -= 1
                generated = result.token_ids
                if len(generated) != output_len:
                    raise ValueError(f"{uid}: unexpected number of generated tokens")
                entry = {
                    "uid": uid, "tag": uid, "tree_id": session_id, "session_id": session_id,
                    "parent": parent, "depth": record["depth"], "t": record["t"],
                    "api_time": record["api_time"],
                    "dispatch_index": record["dispatch_index"], "live_dispatch_index": live_index,
                    "ready_at": ready, "dispatched_at": dispatched,
                    "client_wait_s": dispatched - ready,
                    "parent_completed_at": finished_at.get(parent),
                    "prompt_len": len(prompt), "output_len": output_len,
                    "trace_output_cap": record["output_cap"], "trace_shared_len": shared,
                    "expected_reusable_len": expected, "actual_parent_prefix_len": actual,
                    "prefix_exact": True, "cached_tokens": result.cached_tokens,
                    "prompt_sha256": _ids_sha256(prompt), "generated_sha256": _ids_sha256(generated),
                    "tics": result.tics,
                }
                if save_token_ids:
                    entry.update(prompt_token_ids=prompt, generated_token_ids=generated)
                history.append(entry)
                if children[uid]:
                    live[uid] = (prompt, generated)
                    finished_at[uid] = result.tics[-1]
                finished_uids.add(uid)
                while completed_prefix < len(end_order) and end_order[completed_prefix] in finished_uids:
                    completed_prefix += 1
                    prefix_events[completed_prefix].set()
                events[uid].set()
                if len(history) % 16 == 0 or len(history) == len(requests):
                    print(f"requests done: {len(history)}/{len(requests)}", flush=True)

            ordered_records = sorted(records, key=lambda record: (record["t"], record["dispatch_index"]))
            await _gather(execute(record) for record in ordered_records)
            session_peaks[session_id] = session_peak

        async def worker() -> None:
            nonlocal active_sessions, peak_active_sessions
            for session_id, records in pending:
                active_sessions += 1
                peak_active_sessions = max(peak_active_sessions, active_sessions)
                try:
                    await run_session(session_id, records)
                finally:
                    active_sessions -= 1

        await _gather(worker() for _ in range(min(concurrency, len(sessions))))

    ordered = sorted(history, key=lambda entry: entry["dispatch_index"])
    stats = summarize_requests(ordered, output_cap, api, ignore_eos=True, verified_prefixes=True)
    stats.update(
        sessions=len(sessions), concurrency=concurrency, peak_active_sessions=peak_active_sessions,
        peak_inflight=peak_inflight, peak_inflight_per_session=max(session_peaks.values()),
        dispatch_policy=_DISPATCH_POLICY,
    )
    return stats, ordered


def parse_args(
    argv: list[str] | None, *, dataset: str, out_dir: Path, description: str,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--api", choices=API_CHOICES)
    parser.add_argument("--base-url")
    parser.add_argument("--engine", help="Report label for this engine or cache configuration")
    parser.add_argument("--model", help="Server model name and default tokenizer source")
    parser.add_argument("--tokenizer", "--model-path", dest="tokenizer")
    parser.add_argument("--vocab-size", type=int,
                        help="Override vocabulary size. Without --tokenizer, supply special ID exclusions explicitly")
    parser.add_argument("--safe-min-id", type=int, default=0)
    parser.add_argument("--safe-margin", type=int, default=0, help="Exclude this many IDs at the top of the vocabulary")
    parser.add_argument("--special-token-ids", type=int, nargs="+", default=[],
                        help="Additional token IDs to exclude, especially with --vocab-size")
    parser.add_argument("--dataset", default=dataset)
    parser.add_argument("--max-seq-len", type=int, default=262144)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--num-sessions", type=int, help="Number of sessions, default twice --concurrency")
    parser.add_argument("--output-cap", "--output-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--name")
    parser.add_argument("--out-dir", type=Path, default=out_dir)
    parser.add_argument("--prepare-only", action="store_true", help="Save the workload without contacting a server")
    parser.add_argument("--save-token-ids", action="store_true", help="Include full live token arrays in history.json")
    args = parser.parse_args(argv)
    if not args.prepare_only and (not args.api or not args.base_url):
        parser.error("--api and --base-url are required for a live run")
    if args.vocab_size is None and not (args.tokenizer or args.model):
        parser.error("specify --model, --tokenizer, or --vocab-size for token synthesis")
    if args.num_sessions is None:
        args.num_sessions = 2 * args.concurrency
    if min(args.num_sessions, args.concurrency, args.output_cap, args.max_seq_len) < 1 or (
        not math.isfinite(args.request_timeout) or args.request_timeout <= 0
    ):
        parser.error("session counts, concurrency, lengths, and timeout must be positive")
    if min(args.safe_min_id, args.safe_margin, *args.special_token_ids) < 0 or (
        args.vocab_size is not None and args.vocab_size <= args.safe_min_id + args.safe_margin
    ):
        parser.error("invalid vocabulary bounds or special token IDs")
    if args.name is not None and (Path(args.name).name != args.name or args.name in ("", ".", "..")):
        parser.error("--name must be a single directory name")
    return args


def run_cli(args: argparse.Namespace) -> int:
    vocab_size = args.vocab_size
    special_ids = set(args.special_token_ids)
    tokenizer_source = args.tokenizer or (args.model if vocab_size is None else None)
    if tokenizer_source is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        special_ids.update(tokenizer.all_special_ids)
        if vocab_size is None:
            vocab_size = tokenizer.vocab_size
    mapper = BlockTokenMapper(
        vocab_size, safe_min_id=args.safe_min_id, safe_margin=args.safe_margin,
        special_ids=special_ids, seed=args.seed,
    )
    source = args.dataset
    packaged_source = _ROOT / "datasets" / source
    if not Path(source).expanduser().exists() and packaged_source.is_dir():
        source = packaged_source
    replay = load_replay_history(source, session_limit=args.num_sessions, max_context=args.max_seq_len)
    requests = replay.requests
    sessions = _group_sessions(requests)
    if len(sessions) != args.num_sessions:
        raise ValueError(f"Requested {args.num_sessions} sessions, found {len(sessions)} within the context limit")
    freeinference = replay.path.suffix == ".zst"
    name = args.name or f"{datetime.now():%Y%m%d-%H%M%S}-pid{os.getpid()}"
    run_dir = args.out_dir.resolve() / name
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "dataset": args.dataset, "trace_file": replay.path.name,
        "session_ids": list(sessions), "num_sessions": args.num_sessions,
        "concurrency": args.concurrency,
        "dispatch_policy": _DISPATCH_POLICY,
        "trace_timing": "trace_overlap",
        "output_cap": args.output_cap, "output_len": args.output_cap,
        "max_seq_len": args.max_seq_len, "ignore_eos": True,
        "parent_prefix_policy": "trace_prefix_with_live_parent_output",
        "freeinference_full_prompt_continuation": freeinference,
        "token_synthesis": {
            "scheme": _TOKEN_SYNTHESIS, "vocab_size": vocab_size, "seed": args.seed,
            "safe_min_id": args.safe_min_id, "safe_margin": args.safe_margin,
            "special_token_ids": sorted(special_ids),
        },
        "requests": [
            {
                **{key: record[key] for key in (
                    "uid", "tree_id", "parent", "depth", "t", "api_time", "dispatch_index", "output_cap",
                )},
                "prompt_len": len(record["prompt_token_ids"]),
                "block_size": record["prompt_token_ids"].block_size,
                "block_bases_sha256": _ids_sha256(record["prompt_token_ids"].blocks),
                "trace_generated_sha256": _ids_sha256(record["generated_token_ids"]),
            }
            for record in requests
        ],
    }
    manifest_path = run_dir / "manifest.json"
    save_json(manifest_path, manifest)
    print(f"Prepared {len(sessions)} sessions, {len(requests)} requests: {run_dir}", flush=True)
    if args.prepare_only:
        return 0

    model = args.model or args.tokenizer or "default"
    report = {
        "api": args.api, "engine": args.engine or args.api, "base_url": args.base_url,
        "model": model, "ignore_eos": True, "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "status": "running",
    }
    save_json(run_dir / "report.json", report)
    history: list[dict] = []
    try:
        stats, _ = asyncio.run(run_point(
            args.base_url, model, requests, api=args.api, mapper=mapper,
            concurrency=args.concurrency, output_cap=args.output_cap, max_seq_len=args.max_seq_len,
            request_timeout=args.request_timeout,
            freeinference=freeinference, save_token_ids=args.save_token_ids, history=history,
        ))
        report.update(stats=stats, status="complete")
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_json(run_dir / "history.json", {
            "requests": sorted(history, key=lambda entry: entry["dispatch_index"]),
        })
        save_json(run_dir / "report.json", report)

    print_cache_stats(stats)
    print(f"TTFT avg/p50: {stats['ttft_ms'][0]:.2f}/{stats['ttft_ms'][1]:.2f} ms")
    print(f"TPOT avg/p50: {stats['tpot_ms'][0]:.2f}/{stats['tpot_ms'][1]:.2f} ms")
    print(f"Output: {stats['output_tok_per_s']:.2f} tok/s; requests: {stats['req_per_s']:.2f}/s")
    print(f"Results: {run_dir}")
    return 0
