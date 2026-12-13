import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from datasets.parser import BlockPrompt, ReplayHistory, load_replay_history, replay_history_prefix

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
DATA = ROOT / "datasets/freeinference/2026-09-01.jsonl.zst"
REPLAY_CACHE = EXPERIMENT / ".cache"
RESULTS = EXPERIMENT / "results"
MEMORY_RATIOS = tuple(f"{i / 10:.1f}" for i in range(3, 10))
EXTRAPOLATED_RATIOS = ("1.0", "1.1", "1.2")
FRAMES_AT_90 = 329476
FRAME_BYTES = 262144
INIT_FREE_GIB = 94.05


def lcp(left, right):
    span = min(len(left), len(right))
    mismatches = np.flatnonzero(left[:span] != right[:span])
    return int(mismatches[0]) if mismatches.size else span


def prepare(run_dir):
    trace = load_replay_history(DATA, max_context=262144, session_limit=32)
    session_ids = list(dict.fromkeys(r["tree_id"] for r in trace.requests))
    assert len(session_ids) == 32
    max_id = max(max(max(r["prompt_token_ids"].blocks) + 16, max(r["generated_token_ids"]))
                 for r in trace.requests)
    offsets = {session: i * (max_id + 1) for i, session in enumerate(session_ids)}
    assert max(offsets.values()) + max_id < 2**31
    raw_by_uid, live = {}, {}
    entries = []
    position = parent_edges = output_edges = history_total = max_len = 0

    with (run_dir / "prompts.i32").open("wb") as stream:
        for record in trace.requests:
            uid, parent = record["uid"], record["parent"]
            raw, out = record["prompt_token_ids"], record["generated_token_ids"]
            assert 0 < record["api_time"] and len(out) == record["output_cap"], uid
            assert 0 < len(raw) + len(out) <= 262144, uid
            max_len = max(max_len, len(raw) + len(out))
            offset = offsets[record["tree_id"]]
            prompt = (np.asarray(raw.blocks, dtype=np.int32)[:, None]
                      + np.arange(raw.block_size, dtype=np.int32)).reshape(-1)
            prompt += offset
            output = np.asarray(out, dtype=np.int32) + offset
            actual = 0
            if parent is not None:
                parent_edges += 1
                parent_prompt, parent_out = live[parent]
                shared = replay_history_prefix(record, raw_by_uid[parent])
                parent_full = len(parent_prompt) + len(parent_out)
                continuation = shared == len(parent_prompt) and len(prompt) >= parent_full
                expected = min(parent_full if continuation else shared, parent_full, len(prompt))
                prefix = np.concatenate((parent_prompt, parent_out))
                prompt[:expected] = prefix[:expected]
                output_edges += expected > len(parent_prompt)
                actual = lcp(prompt, prefix)
                assert actual == expected, (uid, actual, expected)
            history_total += actual
            raw_by_uid[uid] = record
            live[uid] = (prompt, output)
            prompt.tofile(stream)
            entries.append({
                key: value for key, value in record.items()
                if key not in ("prompt_token_ids", "generated_token_ids")
            } | {"offset": position, "prompt_len": len(prompt), "generated_token_ids": output.tolist()})
            position += len(prompt)

    trace_meta = {
        "source_sha256": trace.sha256(),
        "requests": entries,
        "session_ids": session_ids,
        "tree_concurrency": 16,
        "parent_edges": parent_edges,
        "edges_inheriting_output": output_edges,
        "historical_tokens": history_total,
        "tokens_in_mapping": position,
        "max_prompt_and_output_tokens": max_len,
    }
    with (run_dir / "prompts.i32").open("rb") as store:
        trace_meta["prompts_sha256"] = hashlib.file_digest(store, "sha256").hexdigest()
    (run_dir / "trace.json").write_text(json.dumps(trace_meta))
    print(f"Selected {len(session_ids)} raw sessions with {len(entries)} requests, "
          f"{parent_edges} verified parent edges, {output_edges} inheriting parent output, "
          f"{history_total:,} historical tokens, longest request {max_len:,}.", flush=True)


class MappedPrompt(BlockPrompt):
    def __init__(self, tokens):
        self.tokens = tokens

    def __len__(self):
        return self.tokens.numel()

    def tensor(self):
        return self.tokens


def historical_prefix(record, parent):
    parent_tokens = np.concatenate((parent["prompt_token_ids"].tensor().numpy(),
                                    np.asarray(parent["generated_token_ids"], dtype=np.int32)))
    return lcp(record["prompt_token_ids"].tensor().numpy(), parent_tokens)


def replay_flashstates(case, packed, trace, calibration):
    from experiment.utils.cpu_replay.flashstates import FlashReplay

    rows = trace["requests"]
    by_uid = {r["uid"]: r for r in rows}
    history = {r["uid"]: historical_prefix(r, by_uid[r["parent"]]) if r["parent"] else 0 for r in rows}
    assert sum(history.values()) == trace["historical_tokens"]
    assert sum(h > 0 for h in history.values()) == trace["parent_edges"]
    assert sum(h > len(by_uid[by_uid[uid]["parent"]]["prompt_token_ids"]) for uid, h in history.items() if h) == trace["edges_inheriting_output"]
    if calibration:
        # C=16: 9,052 usable blocks and one null block.
        case["cache_bytes_per_rank"] = 9053 * 9 * 2**20
    driver = FlashReplay(case, rows, trace["tree_concurrency"])
    config = driver.run()
    assert len(driver.hits) == len(rows)
    details = [
        {"uid": uid, "history_tokens": history[uid], "recoverable": hit,
         "historical_recompute": max(0, history[uid] - hit)}
        for uid, hit in driver.hits.items()
    ]
    missed = sum(d["historical_recompute"] for d in details)
    expected = trace["historical_tokens"]
    result = {
        "execution": "flashstates-cache-replay", "mode": "flashstates", "trace_mode": "trace_overlap",
        "trace_sha256": hashlib.sha256(packed.read_bytes()).hexdigest(), "requests": len(rows),
        "peak_tree_concurrency": driver.client.peak_tree_concurrency,
        "peak_session_inflight": driver.client.peak_session_inflight,
        "memory_ratio": case["memory_ratio"], "cache_bytes_per_rank": case["cache_bytes_per_rank"],
        "flashstates": config, "historical_hit_rate": 1 - missed / expected,
        "totals": {"history_tokens": expected, "history_hit_tokens": expected - missed,
                   "historical_recompute_tokens": missed}, "requests_detail": details,
    }
    if calibration:
        measured = {r["uid"]: r for r in json.loads(calibration.read_text())["requests"]}
        assert measured.keys() == by_uid.keys()
        for uid, r in measured.items():
            assert r["prefix_exact"] and r["expected_reusable_len"] == history[uid]
            assert r["prompt_len"] == len(by_uid[uid]["prompt_token_ids"]) and r["output_len"] == by_uid[uid]["output_cap"]
        actual = sum(max(0, history[uid] - r["cached_tokens"]) for uid, r in measured.items())
        result["calibration"] = {
            "history_sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
            "measured_recompute": actual, "relative_error": (missed - actual) / actual,
            "differences": {uid: hit - measured[uid]["cached_tokens"] for uid, hit in driver.hits.items()
                            if hit != measured[uid]["cached_tokens"]},
        }
    return result


def simulate(ratio, run_dir, out, mode, calibration=None):
    packed = run_dir / "trace.json"
    trace_meta = json.loads(packed.read_text())
    if mode == "flashstates":
        with (run_dir / "prompts.i32").open("rb") as store:
            assert hashlib.file_digest(store, "sha256").hexdigest() == trace_meta["prompts_sha256"]
    tokens = torch.from_file(str(run_dir / "prompts.i32"), size=trace_meta["tokens_in_mapping"], dtype=torch.int32)
    for row in trace_meta["requests"]:
        row["prompt_token_ids"] = MappedPrompt(tokens.narrow(0, row.pop("offset"), row.pop("prompt_len")))
    frames = FRAMES_AT_90 + round((ratio - 0.9) * INIT_FREE_GIB * (2**30 // FRAME_BYTES))
    case = {
        "hardware_name": "2x RTX PRO 6000",
        "cache_bytes_per_rank": frames * FRAME_BYTES,
        "target_frames_per_rank": frames,
        "memory_ratio": ratio,
        "gpu_count": 2, "tp_size": 2, "granularity": 16, "max_seq_len": 262144,
        "max_running_requests": 64, "max_prefill_tokens": 8192,
        "scheduling_policy": "mixed", "mixed_prefill_tokens": 128,
        "eos_token_id": 248044, "output_cap": 1024, "state_cache_dtype": "auto",
        "model": {
            "name": "Qwen3.5-4B", "recurrent_type": "gdn",
            "attention_layers": 8, "linear_layers": 24, "attention_heads": 16, "kv_heads": 4,
            "head_dim": 256, "hidden_size": 2560, "intermediate_size": 9216,
            "linear_key_heads": 16, "linear_value_heads": 32, "linear_key_dim": 128,
            "linear_value_dim": 128, "conv_width": 4,
        },
    }

    tag = f"{ratio:.1f}" if mode == "online" else f"{ratio:.1f}-{mode}"
    if mode == "flashstates":
        if calibration:
            tag = "flashstates-calibration"
        elif ratio == 2.0:
            tag = "flashstates-no-eviction"
        result = replay_flashstates(case, packed, trace_meta, calibration)
        if ratio == 2.0:
            assert result["flashstates"]["evicted_blocks"] == result["flashstates"]["preemptions"] == 0
        (out / f"{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(tag, result["totals"], result.get("calibration", {}))
        return
    from experiment.utils.cpu_replay.replay import replay

    print(f"Starting {tag} with {frames:,} frames, {case['cache_bytes_per_rank'] / 2**30:.2f} GiB per rank", flush=True)
    with patch("experiment.utils.cpu_replay.replay.load_replay_history",
               return_value=ReplayHistory(packed, trace_meta["requests"])), \
         patch("experiment.utils.cpu_replay.replay.replay_history_prefix", historical_prefix):
        result = replay(case, packed, mode, tree_concurrency=trace_meta["tree_concurrency"], trace_mode="trace_overlap",
                        record_layout=False, record_state_usage=True, enable_hit_materialization=True,
                        progress_every=50, heartbeat_seconds=30.)
    assert result["totals"]["history_tokens"] == trace_meta["historical_tokens"]
    assert result["requests"] == len(trace_meta["requests"]) and result["num_frames"] == frames
    assert result["frame_bytes"] == FRAME_BYTES
    (out / f"{tag}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"ratio": ratio, "requests": result["requests"], "totals": result["totals"],
                      "historical_hit_rate": result["historical_hit_rate"], "evictions": result["evictions"]}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description="Replay raw FreeInference at C=16 on CPU.")
    parser.add_argument("action", choices=("prepare", *MEMORY_RATIOS, *EXTRAPOLATED_RATIOS, "2.0"))
    parser.add_argument("--out", default=RESULTS, type=Path)
    parser.add_argument("--cache-dir", default=REPLAY_CACHE, type=Path)
    parser.add_argument("--mode", choices=("online", "default", "flashstates"), default="online")
    parser.add_argument("--calibrate", type=Path, help="C=16 FlashStates history.json at the measured 0.9 budget")
    args = parser.parse_args()
    if args.action == "2.0" and args.mode != "flashstates":
        parser.error("2.0 is a separate FlashStates no-eviction control")
    if args.calibrate and (args.mode != "flashstates" or args.action != "0.9"):
        parser.error("--calibrate requires 0.9 --mode flashstates")

    torch.set_num_threads(1)
    if args.action == "prepare":
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        prepare(args.cache_dir)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        simulate(float(args.action), args.cache_dir, args.out, args.mode, args.calibrate)


if __name__ == "__main__":
    main()
