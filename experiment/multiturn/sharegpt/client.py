"""Token-exact ShareGPT replay with one in-flight generation per session."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import count
from pathlib import Path

from datasets.parser import iter_dataset
from experiment.utils.metrics import print_cache_stats, save_json, summarize_requests
from experiment.utils.serving_client import API_CHOICES, ChatProtocol, extend_prompt, stream_token_ids


@dataclass(frozen=True)
class Turn:
    suffix_ids: tuple[int, ...]
    closing_id: int | None


@dataclass(frozen=True)
class Session:
    uid: str
    turns: tuple[Turn, ...]


def select_sessions(
    dataset: str, protocol: ChatProtocol, *, num_sessions: int, min_turns: int,
    seed: int, output_len: int, max_seq_len: int,
) -> list[Session]:
    candidates: dict[str, tuple[str | None, tuple[str, ...]]] = {}
    for record in iter_dataset(dataset):
        if not record.uid or record.uid in candidates:
            continue
        messages = record.messages
        system = None
        if messages[0].role == "system":
            system = messages[0].content
            messages = messages[1:]
        if not all(
            message.role == ("user" if index % 2 == 0 else "assistant")
            for index, message in enumerate(messages)
        ):
            continue
        users = tuple(message.content for message in messages[::2])
        if len(users) >= min_turns:
            candidates[record.uid] = system, users

    uids = sorted(candidates)
    random.Random(seed).shuffle(uids)
    sessions = []
    for uid in uids:
        system, users = candidates[uid]
        turns = [Turn(protocol.root(users[0], system), None)]
        turns.extend(Turn(*protocol.suffix(user)) for user in users[1:])
        # Reserve a full response at every turn, including the last one.
        if sum(len(turn.suffix_ids) + output_len for turn in turns) > max_seq_len:
            continue
        sessions.append(Session(uid, tuple(turns)))
        if len(sessions) == num_sessions:
            return sessions
    raise ValueError(
        f"Requested {num_sessions} sessions with at least {min_turns} user turns. "
        f"Found {len(sessions)} that fit the context limit."
    )


async def run_point(
    base: str, model: str, sessions: list[Session], *, api: str, output_len: int,
    request_timeout: float, max_seq_len: int, ignore_eos: bool, history: list[dict],
) -> dict:
    import httpx

    dispatch_order = count()
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=30, read=None, write=None, pool=None),
        limits=httpx.Limits(
            max_connections=len(sessions), max_keepalive_connections=len(sessions),
        ),
        trust_env=False,
    ) as client:
        async def replay(session: Session) -> None:
            prior = None
            for index, turn in enumerate(session.turns, start=1):
                uid = f"{session.uid}/turn-{index}"
                prompt, reusable_len = extend_prompt(prior, turn.suffix_ids, turn.closing_id)
                if len(prompt) + output_len > max_seq_len:
                    raise ValueError(f"{uid}: request exceeds --max-seq-len")
                dispatch_index = next(dispatch_order)
                result = await asyncio.wait_for(
                    stream_token_ids(
                        client, base, model, prompt, output_len, uid, api,
                        ignore_eos=ignore_eos, cache_session_id=session.uid,
                    ),
                    timeout=request_timeout,
                )
                record = {
                    "uid": uid, "tag": uid, "session_id": session.uid, "turn": index,
                    "parent": None if prior is None else prior["uid"],
                    "parent_completed_at": None if prior is None else prior["tics"][-1],
                    "dispatch_index": dispatch_index, "prompt_token_ids": prompt,
                    "generated_token_ids": result.token_ids, "tics": result.tics,
                    "expected_reusable_len": reusable_len, "prefix_exact": True,
                }
                if result.cached_tokens is not None:
                    record["cached_tokens"] = result.cached_tokens
                history.append(record)
                prior = record

        tasks = [asyncio.create_task(replay(session)) for session in sessions]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    order = {session.uid: index for index, session in enumerate(sessions)}
    ordered = sorted(history, key=lambda record: (order[record["session_id"]], record["turn"]))
    stats = summarize_requests(ordered, output_len, api, ignore_eos=ignore_eos)
    stats.update(sessions=len(sessions), concurrency=len(sessions), dispatch_policy="serial_per_session")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", choices=API_CHOICES)
    parser.add_argument("--base-url")
    parser.add_argument("--engine", help="Report label for this engine or cache configuration")
    parser.add_argument("--tokenizer", "--model-path", dest="tokenizer", required=True)
    parser.add_argument("--model", help="Served model name, defaults to --tokenizer")
    parser.add_argument("--dataset", default="sharegpt")
    parser.add_argument("--min-turns", type=int, default=6, help="Minimum user turns per session")
    parser.add_argument("--num-sessions", type=int, default=16, help="Sweep 16, 32, 48 and 64 in separate runs")
    parser.add_argument("--warmup-sessions", type=int, default=4, help="Independent sessions before measurement")
    parser.add_argument("--output-len", type=int, default=1024)
    parser.add_argument("--ignore-eos", action="store_true", help="Generate exactly --output-len tokens")
    parser.add_argument("--max-seq-len", type=int, default=18432)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--name")
    parser.add_argument("--prepare-only", action="store_true", help="Save the workload without contacting a server")
    args = parser.parse_args(argv)
    if not args.prepare_only and (not args.api or not args.base_url):
        parser.error("--api and --base-url are required for a live run")
    if args.min_turns < 2:
        parser.error("--min-turns must be at least two")
    if min(args.num_sessions, args.output_len, args.max_seq_len, args.request_timeout) <= 0:
        parser.error("Session count, lengths and timeout must be positive")
    if args.warmup_sessions < 0:
        parser.error("Warmup session count must be nonnegative")
    name = args.name or f"{datetime.now():%Y%m%d-%H%M%S}-pid{os.getpid()}"
    if Path(name).name != name or name in (".", ".."):
        parser.error("--name must be a single directory name")

    from transformers import AutoTokenizer

    protocol = ChatProtocol(AutoTokenizer.from_pretrained(args.tokenizer))
    selected = select_sessions(
        args.dataset, protocol, num_sessions=args.num_sessions + args.warmup_sessions, min_turns=args.min_turns,
        seed=args.seed, output_len=args.output_len, max_seq_len=args.max_seq_len,
    )
    sessions = selected[:args.num_sessions]
    warmup = selected[args.num_sessions:]
    warmup_output_len = min(args.output_len, 64)
    manifest = {
        "dataset": args.dataset, "seed": args.seed, "min_turns": args.min_turns,
        "dispatch_policy": "serial_per_session",
        "chat_template_sha256": hashlib.sha256(protocol.tokenizer.chat_template.encode()).hexdigest(),
        "chat_template_kwargs": protocol.kwargs, "sessions": [asdict(session) for session in sessions],
        "output_len": args.output_len, "max_seq_len": args.max_seq_len, "ignore_eos": args.ignore_eos,
        "warmup_sessions": [asdict(session) for session in warmup],
        "warmup_output_len": warmup_output_len,
    }
    run_dir = args.out_dir.resolve() / name
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "manifest.json", manifest)
    print(f"Prepared {len(sessions)} sessions, {sum(len(session.turns) for session in sessions)} requests: {run_dir}")
    if args.prepare_only:
        return 0

    history: list[dict] = []
    warmup_history: list[dict] = []
    report = {
        "api": args.api, "engine": args.engine or args.api, "base_url": args.base_url,
        "model": args.model or args.tokenizer, "ignore_eos": args.ignore_eos,
        "manifest": str(run_dir / "manifest.json"),
        "manifest_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "status": "running",
    }
    save_json(run_dir / "report.json", report)

    async def run() -> dict:
        model = args.model or args.tokenizer
        common = {
            "api": args.api,
            "request_timeout": args.request_timeout,
            "max_seq_len": args.max_seq_len,
            "ignore_eos": args.ignore_eos,
        }
        if warmup:
            report["warmup"] = await run_point(
                args.base_url, model, warmup, output_len=warmup_output_len, history=warmup_history, **common,
            )
        return await run_point(
            args.base_url, model, sessions, output_len=args.output_len, history=history, **common,
        )

    try:
        report["stats"] = asyncio.run(run())
        report["status"] = "complete"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        save_json(run_dir / "history.json", {"requests": history, "warmup_requests": warmup_history})
        save_json(run_dir / "report.json", report)
    stats = report["stats"]
    print_cache_stats(stats)
    print(f"TTFT P50/P99 {stats['ttft_ms'][1]:.2f}/{stats['ttft_ms'][3]:.2f} ms")
    print(f"Output {stats['output_tok_per_s']:.2f} tok/s")
    print(f"Results: {run_dir}")
    return 0
