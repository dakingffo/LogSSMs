#!/usr/bin/env python3
"""Sweep the production GDN (Gated Delta Net) LogState kernels on SM90+ GPUs.

Run from the repository root with PYTHONPATH=python:. No model weights are needed.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from pprint import pformat
from statistics import median
from unittest.mock import patch


@dataclass(frozen=True)
class Model:
    layers: int
    k_heads: int
    v_heads: int
    k_dim: int
    v_dim: int
    attn_layers: int
    kv_heads: int
    attn_head_dim: int


# Per-rank dimensions at TP=2 (Qwen3.6-27B) and TP=1 (Qwen3.5-4B).
MODELS = {
    "qwen36-27b": Model(48, 8, 24, 128, 128, 16, 2, 256),
    "qwen35-4b": Model(24, 16, 16, 128, 128, 8, 4, 256),
}
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 48, 64)
PREFILL_CASES = (
    (1, 16, 1), (1, 16, 3), (1, 16, 8), (4, 16, 16), (8, 16, 64), (16, 16, 128),
    (1, 32, 4), (4, 32, 16), (16, 32, 128),
)
RESTORE_CASES = tuple(product((1, 4, 8), (1, 4, 8, 16)))
STAGES = ("decode_fp32", "decode_bf16", "state", "output", "kkt", "solve", "wy", "restore")


def candidates(stage):
    if stage in ("decode_fp32", "decode_bf16"):
        return list(product((32, 64, 128), (16, 32, 64), (1, 2, 4), (1, 2, 3, 4)))
    if stage == "state":
        return list(product((32, 64), (2, 4, 8), (2, 3)))
    if stage == "output":
        return list(product((32, 64), (32, 64, 128), (1, 2, 4), (2, 3, 4)))
    if stage == "kkt":
        return list(product((32, 64), (1, 2, 4), (2, 3, 4)))
    if stage == "solve":
        return list(product((1, 2, 4), (2, 3, 4)))
    if stage == "wy":
        return list(product((1, 2, 4), (2, 3, 4)))
    # restore: (tile_k, tile_v, warps, prefetch_threshold)
    return [(bk, bv, warps, pf) for bk, bv, warps, pf in product((32, 64), (32, 64), (2, 4, 8), (4, 8, 16))]


def measure(calls, repetitions, samples):
    import torch

    for call in calls:
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repetitions):
            for call in calls:
                call()
    graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    readings = []
    for _ in range(samples):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        readings.append(start.elapsed_time(end) * 1000 / (repetitions * len(calls)))
    return median(readings)


def make_pool(model, device, granularity, logs, works, *, state_dtype):
    import torch

    from logssms.cache.logstate.frame_pool import MHALogStatePool
    from logssms.cache.logstate.layout import LogStateSlotLayout

    dtype = torch.bfloat16
    conv_dim = 2 * model.k_heads * model.k_dim + model.v_heads * model.v_dim
    layout = LogStateSlotLayout(
        page_size=granularity, granularity=granularity, num_linear_layers=model.layers,
        num_key_heads=model.k_heads, num_value_heads=model.v_heads,
        head_k_dim=model.k_dim, head_v_dim=model.v_dim, conv_dim=conv_dim, state_len=3,
        dtype=dtype, state_dtype=state_dtype,
    )
    kv_bytes = 2 * model.attn_layers * granularity * model.kv_heads * model.attn_head_dim * dtype.itemsize
    frame = layout.select_frame_bytes(kv_bytes, "gdn")
    conv_frames = (layout.conv_state_bytes + frame - 1) // frame
    log_frames = (layout.log_payload_bytes + frame - 1) // frame + (layout.log_decay_bytes + frame - 1) // frame
    work_frames = (model.layers * model.v_heads * layout.head_payload_bytes(frame) + frame - 1) // frame
    frames = max(8, logs * (log_frames + conv_frames) + works * (work_frames + conv_frames))
    pool = MHALogStatePool(
        num_frames=frames, page_size=granularity, granularity=granularity,
        num_attention_layers=model.attn_layers, num_kv_heads=model.kv_heads, head_dim=model.attn_head_dim,
        num_linear_layers=model.layers, num_key_heads=model.k_heads, num_value_heads=model.v_heads,
        head_k_dim=model.k_dim, head_v_dim=model.v_dim, conv_dim=conv_dim, state_len=3,
        device=device, dtype=dtype, state_dtype=state_dtype, recurrent_type="gdn", frame_bytes=frame,
    )
    pool.storage.zero_()
    _, log_slots, work_slots = pool.reserve(logs=logs, works=works)
    return pool, log_slots, work_slots


def decode_case(stage, model, device, bs):
    import torch

    from logssms.cache.logstate.layout import LOG_STATE_REPLAY_WINDOW
    from logssms.kernel.linear_attention.vendor.fla import fused_recurrent

    state_dtype = torch.float32 if stage == "decode_fp32" else torch.bfloat16
    window = LOG_STATE_REPLAY_WINDOW
    pool, logs, works = make_pool(model, device, 16, bs, bs, state_dtype=state_dtype)
    logs, works = (torch.tensor(slots, device=device, dtype=torch.int32) for slots in (logs, works))
    q = torch.rand((bs, 1, model.k_heads, model.k_dim), device=device, dtype=pool.dtype) * 0.1
    k = torch.rand_like(q)
    v = torch.rand((bs, 1, model.v_heads, model.v_dim), device=device, dtype=pool.dtype) * 0.1
    gate = torch.zeros((bs, 1, model.v_heads), device=device, dtype=pool.dtype)
    beta = torch.zeros((bs, 1, model.v_heads), device=device, dtype=pool.dtype)
    A_log = torch.zeros(model.v_heads, device=device, dtype=torch.float32)
    dt_bias = torch.zeros(model.v_heads, device=device, dtype=torch.float32)
    out = torch.empty_like(v)
    positions = [torch.full((bs,), i, device=device, dtype=torch.int32) for i in range(window)]

    def step(i):
        return lambda: fused_recurrent.fused_recurrent_gated_delta_rule_to_logstate(
            q, k, v, gate, beta, A_log, dt_bias, pool, works, logs, positions[i], 0,
            positions[i], enable_eager_state=False, out=out,
        )

    regular, flush = [step(i) for i in range(window - 1)], [step(window - 1)]
    fn_name = "gdn_fp32_decode_config" if stage == "decode_fp32" else "decode_config"

    def run(config, args):
        with patch.object(fused_recurrent, fn_name, return_value=config):
            regular_us = measure(regular, args.repetitions, args.samples)
            flush_us = measure(flush, args.repetitions, args.samples)
        return dict(us=((window - 1) * regular_us + flush_us) / window,
                    non_flush_us=regular_us, flush_us=flush_us)

    return (stage, bs), run


def prefill_case(stage, model, device, requests, chunk_size, chunks):
    import torch

    from logssms.kernel.linear_attention.state_io import ChunkLogIO, ChunkStateIO
    from logssms.kernel.linear_attention.vendor.fla import (
        chunk_delta_h, chunk_o, chunk_scaled_dot_kkt, solve_tril, wy_fast,
    )
    from logssms.layers.linear_attention_backend.standard import PackedLinearIndices

    base, remainder = divmod(chunks, requests)
    lengths = [(base + (i < remainder)) * chunk_size for i in range(requests)]
    indices = PackedLinearIndices.from_lengths(lengths, device, chunk_size)
    tokens = chunks * chunk_size
    dtype = torch.bfloat16
    q = torch.rand((1, tokens, model.v_heads, model.k_dim), device=device, dtype=dtype) * 0.1
    k = torch.rand_like(q)
    v = torch.rand((1, tokens, model.v_heads, model.v_dim), device=device, dtype=dtype) * 0.1
    beta = torch.full((1, tokens, model.v_heads), 0.1, device=device, dtype=torch.float32)
    g = torch.full((1, tokens, model.v_heads), -0.1, device=device, dtype=torch.float32)

    if stage == "kkt":
        def run(config, args):
            bk, warps, stages = config
            def call():
                return chunk_scaled_dot_kkt.chunk_scaled_dot_kkt_fwd(
                    k, g=g, beta=beta, cu_seqlens=indices.cu_seqlens,
                    chunk_indices=indices.chunk_indices, chunk_size=chunk_size,
                )
            with patch.object(chunk_scaled_dot_kkt, "prefill_config",
                              return_value=dict(BK=bk, num_warps=warps, num_stages=stages)):
                return dict(us=measure([call], args.repetitions, args.samples))
    elif stage == "solve":
        A = torch.zeros((1, tokens, model.v_heads, chunk_size), device=device, dtype=torch.float32)
        def run(config, args):
            warps, stages = config
            def call():
                return solve_tril.solve_tril(
                    A, cu_seqlens=indices.cu_seqlens, chunk_indices=indices.chunk_indices,
                    output_dtype=dtype,
                )
            with patch.object(solve_tril, "prefill_config",
                              return_value=dict(DOT_PRECISION="ieee", num_warps=warps, num_stages=stages)):
                return dict(us=measure([call], args.repetitions, args.samples))
    elif stage == "wy":
        A = torch.zeros((1, tokens, model.v_heads, chunk_size), device=device, dtype=dtype)
        def run(config, args):
            warps, stages = config
            def call():
                return wy_fast.recompute_w_u_fwd(
                    k, v, beta, A, g=g, cu_seqlens=indices.cu_seqlens,
                    chunk_indices=indices.chunk_indices,
                )
            with patch.object(wy_fast, "prefill_config",
                              return_value=dict(num_warps=warps, num_stages=stages)):
                return dict(us=measure([call], args.repetitions, args.samples))
    elif stage == "state":
        pool, logs, works = make_pool(model, device, chunk_size, chunks, requests, state_dtype=torch.float32)
        w_t = torch.rand_like(k)
        u_t = torch.rand_like(v)
        works_t = torch.tensor(works, device=device, dtype=torch.int32)
        no_writes = torch.full((chunks,), -1, device=device, dtype=torch.int32)
        io = ChunkStateIO(
            storage=pool.storage.view(pool.state_dtype), read_slots=works_t, chunk_write_slots=no_writes,
            final_write_slots=works_t, payload_frames=pool.payload_frame_table,
            frame_bytes=pool.frame_bytes, head_payload_bytes=pool.head_payload_bytes,
            layer=0, num_layers=model.layers, granularity=chunk_size, page_size=chunk_size,
        )
        log_io = ChunkLogIO(
            slots=torch.tensor(logs, device=device, dtype=torch.int32).repeat_interleave(chunk_size),
            token_offsets=(torch.arange(tokens, device=device, dtype=torch.int32) % chunk_size),
            decay_frames=pool.decay_frame_table, gate=g.squeeze(0), page_size=chunk_size,
            decay_record_bytes=pool.layout.log_decay_bytes, num_key_heads=model.k_heads,
        )
        def run(config, args):
            bv, warps, stages = config
            def call():
                return chunk_delta_h.chunk_gated_delta_rule_fwd_h(
                    k, w_t, u_t, g, io, indices.cu_seqlens, chunk_size=chunk_size,
                    chunk_indices=indices.chunk_indices, chunk_offsets=indices.chunk_offsets, log_io=log_io,
                )
            with patch.object(chunk_delta_h, "prefill_state_config",
                              side_effect=lambda *a, **kw: dict(BV=bv, num_warps=warps, num_stages=stages)):
                return dict(us=measure([call], args.repetitions, args.samples))
    else:  # output
        h = torch.zeros((1, chunks, model.v_heads, model.k_dim, model.v_dim), device=device, dtype=dtype)
        def run(config, args):
            bk, bv, warps, stages = config
            def call():
                return chunk_o.chunk_fwd_o(
                    q, k, v, h, g=g, scale=model.k_dim ** -0.5, cu_seqlens=indices.cu_seqlens,
                    chunk_indices=indices.chunk_indices, chunk_size=chunk_size,
                )
            with patch.object(chunk_o, "prefill_config",
                              return_value=dict(BK=bk, BV=bv, num_warps=warps, num_stages=stages)):
                return dict(us=measure([call], args.repetitions, args.samples))

    return (stage, requests, chunk_size, chunks), run


def restore_case(model, device, tasks, segments_per_task):
    import torch

    from logssms.kernel.linear_attention import logstate

    pool, logs, works = make_pool(model, device, 16, tasks * segments_per_task, 2 * tasks, state_dtype=torch.float32)
    chains = [
        (source, [(slot, 0, 16) for slot in logs[i * segments_per_task:(i + 1) * segments_per_task]], out)
        for i, (source, out) in enumerate(zip(works[:tasks], works[tasks:], strict=True))
    ]

    def run(config, args):
        launch = logstate.call_cuda_ffi
        with (patch.object(logstate, "construction_config", return_value=config),
              patch.object(logstate, "call_cuda_ffi") as record):
            logstate.restore_log_state_chains(pool, chains)
        launch_args = record.call_args.args
        return dict(us=measure([lambda: launch(*launch_args)], args.repetitions, args.samples))

    return ("restore", tasks, len(logs)), run


def workloads(stage):
    if stage in ("decode_fp32", "decode_bf16"):
        return [(bs,) for bs in BATCH_SIZES]
    if stage == "restore":
        return list(RESTORE_CASES)
    return list(PREFILL_CASES)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["qwen36-27b"])
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke_cpu:
        for name in args.models:
            for stage in args.stages:
                print(f"{name:10s} {stage:11s} {len(workloads(stage)):2d} workloads × {len(candidates(stage)):3d} configs")
        return 0

    import torch

    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(device)
    print(f"GPU: {torch.cuda.get_device_name(device)} (sm_{cap[0]}{cap[1]})", flush=True)

    summary = {"gpu": torch.cuda.get_device_name(device), "capability": list(cap), "stages": {}}
    with torch.inference_mode():
        for name in args.models:
            model = MODELS[name]
            for stage in args.stages:
                stage_out = {}
                cands = candidates(stage)
                for wl in workloads(stage):
                    if stage in ("decode_fp32", "decode_bf16"):
                        key, run = decode_case(stage, model, device, *wl)
                    elif stage == "restore":
                        key, run = restore_case(model, device, *wl)
                    else:
                        key, run = prefill_case(stage, model, device, *wl)
                    trials = []
                    for cfg in cands:
                        try:
                            trials.append(dict(config=list(cfg), **run(cfg, args)))
                        except Exception as exc:
                            trials.append(dict(config=list(cfg), error=str(exc)))
                    valid = [t for t in trials if "us" in t]
                    if not valid:
                        raise RuntimeError(f"All {stage} candidates failed for {name} {wl}: {trials[0]}")
                    best = min(valid, key=lambda t: t["us"])
                    stage_out[str(key)] = {"best_config": best["config"], "result": best, "trials": trials}
                    print(f"[{name}][{stage:11s}] {str(key):26s} -> {best['config']} ({best['us']:.2f} us)", flush=True)
                    del run
                summary["stages"][f"{name}:{stage}"] = stage_out

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2))
        print(f"Saved: {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
