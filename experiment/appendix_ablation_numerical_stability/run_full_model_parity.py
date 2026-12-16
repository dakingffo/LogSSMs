"""Full-model multi-turn numerical parity evaluation for Appendix D.1.

Compares Cold Direct Prefill vs. LogState production serving path under repeated
prefix hit -> Log-chain state recovery (ParallelConstructionKernel) -> hit-time
Log-to-Checkpoint materialization across 8 chained turns (r = 1..8) on the full
24-layer Qwen3.5-2B (FP32 state) and Falcon-H1-1.5B-Instruct (BF16 state) models.

Each turn r-1 prefills 256 new tokens and runs 320 teacher-forced decode steps
(256 main-branch tokens + 64 diverging tail tokens). Turn r then branches at
512*r strictly inside turn r-1's decode-generated output, so every 512-token
Log recovery chain spans 256 prefill-written Logs followed by 256 decode-written
Logs at the default storage granularity g = 16.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "results"

MODELS: dict[str, dict[str, Any]] = {
    "qwen": {
        "name": "Qwen3.5-2B",
        "path": os.environ.get("QWEN_MODEL_PATH", str(Path.home() / "models/huggingface/Qwen3.5-2B")),
        "state_dtype": "fp32",
        "memory_ratio": 0.85,
    },
    "falcon": {
        "name": "Falcon-H1-1.5B-Instruct",
        "path": os.environ.get("FALCON_MODEL_PATH", str(Path.home() / "models/huggingface/Falcon-H1-1.5B-Instruct")),
        "state_dtype": "bf16",
        "memory_ratio": 0.85,
    },
}

TURN_STEP = 512
PREFILL_SUFFIX = 256
DECODE_MAIN = TURN_STEP - PREFILL_SUFFIX  # 256 decode-written tokens on main branch
TAIL_PAD = 64  # diverging decode tail past 512*r so 512*r is strictly interior to decode output
EVAL_TOKENS = 64
NUM_TURNS = 8  # r = 1..8 recoveries (plus turn 0 warm-up)
GRANULARITY = 16


def load_corpus_text(min_chars: int = 200_000) -> str:
    parts: list[str] = []
    total = 0
    for path in sorted((REPO_ROOT / "python" / "logssms").rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        parts.append(f"# FILE: {path.relative_to(REPO_ROOT)}\n{text}\n")
        total += len(text)
        if total >= min_chars:
            break
    return "\n".join(parts)


def build_turn_sequences(model_path: str) -> list[dict[str, Any]]:
    """Build deterministic multi-turn branching sequences so turn r matches
    exactly 512 * r tokens of turn r-1, splitting strictly inside turn r-1's
    decode-generated output (256 prefill-written Logs + 256 decode-written Logs).
    """
    tok = AutoTokenizer.from_pretrained(model_path)
    corpus = load_corpus_text()
    ids = tok.encode(corpus, add_special_tokens=False)
    needed = (NUM_TURNS + 2) * TURN_STEP + (NUM_TURNS + 2) * (TAIL_PAD + EVAL_TOKENS) + 4096
    while len(ids) < needed:
        ids = ids + ids

    main_len = (NUM_TURNS + 1) * TURN_STEP + PREFILL_SUFFIX
    main_ids = ids[:main_len]
    aux_offset = main_len + 1024

    turns: list[dict[str, Any]] = []
    for r in range(NUM_TURNS + 1):
        match_len = r * TURN_STEP
        prompt_end = match_len + PREFILL_SUFFIX
        branch_end = (r + 1) * TURN_STEP
        pad_start = aux_offset + r * (TAIL_PAD + 64)
        tail_pad = list(ids[pad_start : pad_start + TAIL_PAD])
        if branch_end < len(main_ids) and tail_pad[0] == main_ids[branch_end]:
            tail_pad[0] = ids[pad_start + TAIL_PAD + 1]
        prompt_ids = list(main_ids[:prompt_end])
        decode_ids = list(main_ids[prompt_end:branch_end]) + tail_pad
        assert len(decode_ids) == DECODE_MAIN + TAIL_PAD
        assert len(decode_ids) >= EVAL_TOKENS
        turns.append({
            "recovery_idx": r,
            "expected_match_len": match_len,
            "prompt_ids": prompt_ids,
            "decode_ids": decode_ids,
            "eval_ids": decode_ids[:EVAL_TOKENS],
        })
    return turns


def compute_turn_metrics(cold_logits: torch.Tensor, log_logits: torch.Tensor) -> dict[str, Any]:
    c = cold_logits.double()
    l = log_logits.double()
    diff_norm = (l - c).norm(dim=-1)
    ref_norm = c.norm(dim=-1).clamp_min(1e-12)
    rel_l2_per_pos = diff_norm / ref_norm

    log_p_cold = F.log_softmax(c, dim=-1)
    log_p_log = F.log_softmax(l, dim=-1)
    p_cold = log_p_cold.exp()
    kl_per_pos = (p_cold * (log_p_cold - log_p_log)).sum(dim=-1).clamp_min(0.0)

    top1_match = (l.argmax(dim=-1) == c.argmax(dim=-1)).double()
    max_abs = (l - c).abs().max().item()

    return {
        "logit_rel_l2_mean": float(rel_l2_per_pos.mean().item()),
        "logit_rel_l2_max": float(rel_l2_per_pos.max().item()),
        "kl_mean": float(kl_per_pos.mean().item()),
        "kl_max": float(kl_per_pos.max().item()),
        "top1_agreement_pct": float(100.0 * top1_match.mean().item()),
        "top1_matched": int(top1_match.sum().item()),
        "eval_positions": int(c.shape[0]),
        "logit_max_abs": float(max_abs),
    }


def run_model_worker(model_key: str, out_json: Path) -> None:
    from logssms.cache import LogStateCacheConfig
    from logssms.cache.logstate.prefix_cache import LogStateCacheHandle
    from logssms.core import Batch, Request, SamplingParams
    from logssms.distributed import DistributedInfo
    from logssms.engine import Engine
    from logssms.scheduler.config import SchedulerConfig
    from logssms.scheduler.prefill import PendingRequest
    from logssms.scheduler.table import TableManager

    spec = MODELS[model_key]
    state_dtype = torch.float32 if spec["state_dtype"] == "fp32" else torch.bfloat16
    turns = build_turn_sequences(spec["path"])
    max_seq = max(len(t["prompt_ids"]) + len(t["decode_ids"]) + 64 for t in turns)

    cfg = SchedulerConfig(
        model_path=spec["path"],
        tp_info=DistributedInfo(0, 1),
        dtype=torch.bfloat16,
        state_cache_dtype=state_dtype,
        max_running_req=4,
        max_prefill_tokens=8192,
        memory_ratio=spec["memory_ratio"],
        cuda_graph_bs=[],
        max_seq_len_override=max_seq,
        cache_type="logstate",
        cache_config=LogStateCacheConfig(
            granularity=GRANULARITY,
            enable_hit_materialization=True,
        ),
    )
    engine = Engine(cfg)
    cache_manager = engine.cache_manager
    table_manager = TableManager(cfg.max_running_req, engine.page_table)
    pool = cache_manager.logstate_pool

    counters = {
        "restore_calls": 0,
        "recovered_log_tokens": 0,
        "materialized_checkpoints": 0,
    }
    orig_restore = pool.kernels.restore
    orig_materialize = pool.materialize_groups

    def wrapped_restore(p, chains):
        counters["restore_calls"] += len(chains)
        for ch in chains:
            logs = ch.logs if hasattr(ch, "logs") else ch[1]
            counters["recovered_log_tokens"] += sum(
                (seg[2] - seg[1]) if isinstance(seg, tuple) else (seg.end - seg.begin)
                for seg in logs
            )
        return orig_restore(p, chains)

    def wrapped_materialize(groups, works):
        counters["materialized_checkpoints"] += len(groups)
        return orig_materialize(groups, works)

    pool.kernels.restore = wrapped_restore
    pool.materialize_groups = wrapped_materialize

    def run_pass(mode: str, uid_base: int) -> tuple[list[dict[str, Any]], dict[int, torch.Tensor]]:
        records: list[dict[str, Any]] = []
        logits_by_turn: dict[int, torch.Tensor] = {}

        with torch.cuda.stream(engine.stream), torch.inference_mode():
            for idx, turn in enumerate(turns):
                r = turn["recovery_idx"]
                if mode == "cold" and r == 0:
                    continue

                prompt_t = torch.tensor(turn["prompt_ids"], dtype=torch.int32, device="cpu")
                decode_ids: list[int] = turn["decode_ids"]
                eval_ids: list[int] = turn["eval_ids"]
                run_decode_steps = (len(eval_ids) - 1) if mode == "cold" else len(decode_ids)
                uid = uid_base + idx + 1

                before = dict(counters)
                pending = PendingRequest(
                    uid=uid,
                    input_ids=prompt_t,
                    sampling_params=SamplingParams(temperature=0.0, max_tokens=run_decode_steps + 1),
                    cache_session_id="parity-session",
                )
                admission = cache_manager.begin_prefill_admission((), ())
                alloc = cache_manager.admit_prefill(
                    pending,
                    admission,
                    lambda remain: remain,
                    lambda: table_manager.allocate(),
                )
                assert not isinstance(alloc, str), f"admit_prefill failed: {alloc}"

                handle = alloc.handle
                assert isinstance(handle, LogStateCacheHandle)
                matched_len = alloc.cached_len
                if mode == "cold":
                    assert matched_len == 0, f"Expected cold miss, got matched_len={matched_len}"
                else:
                    assert matched_len == turn["expected_match_len"], (
                        f"Turn r={r}: expected match {turn['expected_match_len']}, got {matched_len}"
                    )

                if matched_len > 0:
                    table_manager.token_pool[alloc.table_idx][:matched_len].copy_(
                        prompt_t[:matched_len].pin_memory(), non_blocking=True
                    )

                req = Request(
                    input_ids=prompt_t,
                    table_idx=alloc.table_idx,
                    cached_len=matched_len,
                    output_len=run_decode_steps + 1,
                    uid=uid,
                    sampling_params=pending.sampling_params,
                    cache_handle=handle,
                    max_device_len=len(turn["prompt_ids"]) + run_decode_steps + 1,
                )
                table_manager.token_pool[req.table_idx][matched_len : req.device_len].copy_(
                    prompt_t[matched_len : req.device_len].pin_memory(), non_blocking=True
                )

                # Prefill forward -> logits[0] predicts eval_ids[0]
                prefill_batch = Batch(reqs=[req], phase="prefill")
                fwd_in = engine.prepare_batch(prefill_batch, cache_manager)
                prefill_batch.input_ids = table_manager.token_pool[fwd_in.input_tuple]
                with engine.ctx.forward_batch(prefill_batch):
                    prefill_logits = engine.model.forward()
                cache_manager.after_forward(prefill_batch)

                turn_logits = [prefill_logits[0].float().cpu()]

                # Teacher-forced decode steps:
                # - first EVAL_TOKENS-1 steps record logits predicting eval_ids[1..EVAL_TOKENS-1]
                # - remaining steps (logstate mode) write decode Logs through 512*(r+1) + TAIL_PAD
                req.complete_n(1)
                for step in range(run_decode_steps):
                    tok_id = decode_ids[step]
                    req.append_host(torch.tensor([tok_id], dtype=torch.int32))
                    table_manager.token_pool[req.table_idx, req.cached_len] = tok_id
                    decode_batch = Batch(reqs=[req], phase="decode")
                    fwd_in = engine.prepare_batch(decode_batch, cache_manager)
                    decode_batch.input_ids = table_manager.token_pool[fwd_in.input_tuple]
                    with engine.ctx.forward_batch(decode_batch):
                        step_logits = engine.model.forward()
                    cache_manager.after_forward(decode_batch)
                    if step < len(eval_ids) - 1:
                        turn_logits.append(step_logits[0].float().cpu())
                    req.complete_n(1)

                torch.cuda.synchronize()
                delta = {k: counters[k] - before[k] for k in counters}

                if mode == "logstate":
                    cache_manager.cache_req(req, finished=True)
                else:
                    req.cached_len = 0
                    cache_manager.free_to_cached(req)
                    cache_manager.cache_req(req, finished=True)
                table_manager.free(req.table_idx)

                if r >= 1:
                    logits_by_turn[r] = torch.stack(turn_logits, dim=0)
                    records.append({
                        "recovery_idx": r,
                        "prompt_len": len(turn["prompt_ids"]),
                        "matched_len": matched_len,
                        "base_checkpoint_slot": handle.recovery.base_checkpoint_slot,
                        "restore_calls": delta["restore_calls"],
                        "recovered_log_tokens": delta["recovered_log_tokens"],
                        "materialized_checkpoints": delta["materialized_checkpoints"],
                    })
                    print(
                        f"[{spec['name']} | {mode}] r={r} prompt={len(turn['prompt_ids'])} "
                        f"match={matched_len} base_ckpt={handle.recovery.base_checkpoint_slot} "
                        f"restore={delta['restore_calls']} rec_toks={delta['recovered_log_tokens']} "
                        f"mat_ckpt={delta['materialized_checkpoints']}",
                        flush=True,
                    )
        return records, logits_by_turn

    print(f"\n=== [{spec['name']}] Pass 1: Cold Direct Prefill ===", flush=True)
    _, cold_logits = run_pass("cold", uid_base=100)
    print(f"\n=== [{spec['name']}] Pass 2: LogState Multi-Turn ===", flush=True)
    log_records, log_logits = run_pass("logstate", uid_base=200)

    turn_rows = []
    cum_restores = 0
    cum_mats = 0
    for rec in log_records:
        r = rec["recovery_idx"]
        cum_restores += rec["restore_calls"]
        cum_mats += rec["materialized_checkpoints"]
        metrics = compute_turn_metrics(cold_logits[r], log_logits[r])
        row = {
            **rec,
            "cum_restore_calls": cum_restores,
            "cum_materialized_checkpoints": cum_mats,
            **metrics,
        }
        turn_rows.append(row)
        print(
            f"[{spec['name']} | PARITY] r={r} rel_l2={row['logit_rel_l2_mean']:.2e} "
            f"kl={row['kl_mean']:.2e} top1={row['top1_agreement_pct']:.1f}% "
            f"({row['top1_matched']}/{row['eval_positions']})",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "name": spec["name"],
        "state_dtype": spec["state_dtype"].upper(),
        "turns": turn_rows,
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", choices=list(MODELS.keys()))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--models", nargs="+", choices=list(MODELS.keys()), default=["qwen", "falcon"])
    args = parser.parse_args()

    if args.worker:
        assert args.model and args.out
        run_model_worker(args.model, args.out)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / "_tmp_parity"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, Any] = {
        "config": {
            "turn_step": TURN_STEP,
            "prefill_suffix": PREFILL_SUFFIX,
            "decode_main": DECODE_MAIN,
            "tail_pad": TAIL_PAD,
            "eval_tokens": EVAL_TOKENS,
            "num_turns": NUM_TURNS,
            "granularity": GRANULARITY,
        },
        "models": {},
    }

    for mkey in args.models:
        out_json = tmp_dir / f"{mkey}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--model", mkey,
            "--out", str(out_json),
        ]
        subprocess.run(cmd, check=True)
        all_results["models"][mkey] = json.loads(out_json.read_text(encoding="utf-8"))

    json_path = OUT_DIR / "full_model_parity.json"
    json_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    lines = [
        "| Model (State Dtype) | Turn $r$ | Prompt Len | Matched KV | Base Ckpt | Cum. Mats | Logit Rel-$L_2$ | Mean KL | Top-1 Agree (%) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for mkey in args.models:
        m = all_results["models"][mkey]
        for row in m["turns"]:
            base_s = "yes" if row["base_checkpoint_slot"] is not None else "root"
            lines.append(
                f"| {m['name']} ({m['state_dtype']}) | {row['recovery_idx']} | {row['prompt_len']} | "
                f"{row['matched_len']} | {base_s} | {row['cum_materialized_checkpoints']} | "
                f"{row['logit_rel_l2_mean']:.2e} | {row['kl_mean']:.2e} | "
                f"{row['top1_agreement_pct']:.1f}% ({row['top1_matched']}/{row['eval_positions']}) |"
            )
    md_text = "\n".join(lines) + "\n"
    md_path = OUT_DIR / "full_model_parity_table.md"
    md_path.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
