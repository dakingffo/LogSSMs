#!/usr/bin/env python3
"""Sweep the production Mamba-2 LogState kernels on SM90 and newer GPUs.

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
from statistics import mean, median
from unittest.mock import patch


@dataclass(frozen=True)
class Model:
    layers: int
    heads: int
    groups: int
    state_dim: int
    head_dim: int
    kv_heads: int


# Per-rank dimensions from the Falcon-H1 Instruct configs at TP=2.
MODELS = {
    "3b": Model(32, 16, 1, 256, 128, 1),
    "34b": Model(72, 16, 1, 256, 128, 2),
}
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 48, 64)
PREFILL_CASES = ((1, 16, 1), (1, 16, 8), (4, 16, 16), (8, 16, 64), (16, 16, 128),
                 (4, 32, 16), (16, 32, 128), (16, 64, 128))
RESTORE_CASES = tuple(product((1, 4, 8), (1, 4, 8)))
STAGES = ("replay", "eager", "state", "output", "restore")
TABLES = {
    "replay": "_MAMBA2_SM90_DECODE", "eager": "_MAMBA2_SM90_DECODE",
    "state": "_MAMBA2_SM90_PREFILL_STATE", "output": "_MAMBA2_SM90_PREFILL_OUTPUT",
    "restore": "_MAMBA2_SM90_RESTORE",
}


def candidates(stage, model):
    if stage in ("replay", "eager"):
        return list(product((32, 64, 128) if stage == "replay" else (32, 64, 128, 256),
                            (16, 32, 64), (1, 2, 4), (1, 2, 3, 4)))
    if stage == "state":
        return [
            (bk, tiles, bv, warps, stages)
            for bk, tiles, bv, warps, stages in product((32, 64), (1, 2, 4), (32, 64), (2, 4, 8), (2, 3))
            if model.state_dim % (bk * tiles) == 0
        ]
    if stage == "output":
        return list(product((32, 64), (32, 64, 128), (1, 2, 4), (2, 3, 4)))
    return [(bk, bv, warps, 8) for bk, bv, warps in product((32, 64), (32, 64), (2, 4, 8))]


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


def make_pool(model, device, granularity, logs, works):
    import torch

    from logssms.cache.logstate.frame_pool import MHALogStatePool
    from logssms.cache.logstate.layout import LogStateSlotLayout

    dtype = torch.bfloat16
    conv_dim = model.heads * model.head_dim + 2 * model.groups * model.state_dim
    layout = LogStateSlotLayout(
        page_size=granularity, granularity=granularity, num_linear_layers=model.layers,
        num_key_heads=model.groups, num_value_heads=model.heads, head_k_dim=model.state_dim,
        head_v_dim=model.head_dim, conv_dim=conv_dim, state_len=3, dtype=dtype, state_dtype=dtype,
    )
    kv_bytes = 2 * model.layers * granularity * model.kv_heads * 128 * dtype.itemsize
    frame = layout.select_frame_bytes(kv_bytes, "mamba2")
    conv_frames = (layout.conv_state_bytes + frame - 1) // frame
    log_frames = (layout.log_payload_bytes + frame - 1) // frame + (layout.log_decay_bytes + frame - 1) // frame
    work_frames = (model.layers * model.heads * layout.head_payload_bytes(frame) + frame - 1) // frame
    # Include descriptor capacity and enough space to reserve the exact workload.
    frames = max(8, logs * (log_frames + conv_frames) + works * (work_frames + conv_frames))
    pool = MHALogStatePool(
        num_frames=frames, page_size=granularity, granularity=granularity,
        num_attention_layers=model.layers, num_kv_heads=model.kv_heads, head_dim=128,
        num_linear_layers=model.layers, num_key_heads=model.groups, num_value_heads=model.heads,
        head_k_dim=model.state_dim, head_v_dim=model.head_dim, conv_dim=conv_dim, state_len=3,
        device=device, dtype=dtype, state_dtype=dtype, recurrent_type="mamba2", frame_bytes=frame,
    )
    pool.storage.zero_()
    _, log_slots, work_slots = pool.reserve(logs=logs, works=works)
    return pool, log_slots, work_slots


def decode_case(stage, model, device, bs):
    import torch

    from logssms.cache.logstate.layout import LOG_STATE_REPLAY_WINDOW
    from logssms.kernel.linear_attention.vendor.fla.mamba2 import replay
    from logssms.layers.mamba2 import Mamba2Config

    window = LOG_STATE_REPLAY_WINDOW
    pool, logs, works = make_pool(model, device, 16, bs, bs)
    logs, works = (torch.tensor(slots, device=device, dtype=torch.int32) for slots in (logs, works))
    cfg = Mamba2Config(model.heads, model.groups, model.head_dim, model.state_dim, 3, 0)
    xbc = torch.rand((bs, cfg.conv_dim), device=device, dtype=pool.dtype) * .1
    dt = torch.zeros((bs, model.heads), device=device, dtype=pool.dtype)
    A, bias, D = (torch.zeros(model.heads, device=device) for _ in range(3))
    out = torch.empty((bs, model.heads, model.head_dim), device=device, dtype=pool.dtype)
    positions = [torch.full((bs,), i, device=device, dtype=torch.int32) for i in range(window)]

    def step(i):
        return lambda: replay.mamba2_decode_to_logstate(
            xbc, dt, A, bias, D, cfg, pool, works, logs, positions[i], positions[i],
            eager=stage == "eager", out=out,
        )

    regular, flush = [step(i) for i in range(window - 1)], [step(window - 1)]

    def run(config, args):
        with patch.object(replay, "mamba2_decode_config", return_value=config):
            regular_us = measure(regular, args.repetitions, args.samples)
            flush_us = measure(flush, args.repetitions, args.samples)
        return dict(us=((window - 1) * regular_us + flush_us) / window,
                    non_flush_us=regular_us, flush_us=flush_us)

    return (stage == "replay", model.state_dim, model.head_dim, bs * model.heads), run


def prefill_case(stage, model, device, requests, chunk_size, chunks):
    import torch

    from logssms.kernel.linear_attention.state_io import ChunkLogIO, ChunkStateIO
    from logssms.kernel.linear_attention.vendor.fla import chunk_o
    from logssms.kernel.linear_attention.vendor.fla.mamba2 import chunk
    from logssms.layers.linear_attention_backend.standard import PackedLinearIndices

    pool, logs, works = make_pool(model, device, chunk_size, chunks if stage == "state" else 0, requests)
    base, remainder = divmod(chunks, requests)
    lengths = [(base + (i < remainder)) * chunk_size for i in range(requests)]
    indices = PackedLinearIndices.from_lengths(lengths, device, chunk_size)
    tokens = chunks * chunk_size
    keys = torch.rand((tokens, model.groups, model.state_dim), device=device, dtype=pool.dtype) * .1
    queries = torch.rand_like(keys)
    values = torch.rand((tokens, model.heads, model.head_dim), device=device, dtype=pool.dtype) * .1
    decay = torch.full((tokens, model.heads), -.1, device=device, dtype=torch.float32)
    cumulative_gate = (decay * (torch.arange(tokens, device=device) % chunk_size + 1)[:, None]
                       * 1.4426950216).unsqueeze(0)
    D = torch.ones(model.heads, device=device)
    steps = torch.ones_like(decay)
    xbc, out = values.flatten(1), torch.empty_like(values)

    if stage == "state":
        works = torch.tensor(works, device=device, dtype=torch.int32)
        no_writes = torch.full((chunks,), -1, device=device, dtype=torch.int32)
        io = ChunkStateIO(
            storage=pool.storage.view(pool.state_dtype), read_slots=works, chunk_write_slots=no_writes,
            final_write_slots=works, payload_frames=pool.payload_frame_table,
            frame_bytes=pool.frame_bytes, head_payload_bytes=pool.head_payload_bytes,
            layer=0, num_layers=model.layers, granularity=chunk_size, page_size=chunk_size,
        )
        log_io = ChunkLogIO(
            slots=torch.tensor(logs, device=device, dtype=torch.int32).repeat_interleave(chunk_size),
            token_offsets=(torch.arange(tokens, device=device, dtype=torch.int32) % chunk_size),
            decay_frames=pool.decay_frame_table, gate=None, page_size=chunk_size,
            decay_record_bytes=pool.layout.log_decay_bytes, num_key_heads=model.groups,
        )

        def run(config, args):
            bk, tiles, bv, warps, stages = config
            def run_state():
                return chunk.mamba2_prefill(
                    xbc, keys, queries, values, decay, D, io, indices, chunk_size,
                    log_io=log_io, out=out, steps=steps, cumulative_gate=cumulative_gate,
                )
            with (patch.object(chunk, "mamba2_prefill_state_config",
                               side_effect=lambda *a, **kw: (bk, tiles, dict(BV=bv, num_warps=warps, num_stages=stages))),
                  patch.object(chunk, "chunk_fwd_o", return_value=None)):
                return dict(us=measure([run_state], args.repetitions, args.samples))
    else:
        hidden = torch.zeros((1, chunks, model.heads, model.state_dim, model.head_dim),
                             device=device, dtype=pool.dtype)
        def run(config, args):
            bk, bv, warps, stages = config
            def run_output():
                return chunk_o.chunk_fwd_o(
                    queries.unsqueeze(0), keys.unsqueeze(0), values.unsqueeze(0), hidden,
                    g=cumulative_gate, scale=1., cu_seqlens=indices.cu_seqlens,
                    chunk_indices=indices.chunk_indices, chunk_size=chunk_size, out=out.unsqueeze(0),
                    skip=values.unsqueeze(0), skip_weight=D, value_steps=steps,
                )
            with patch.object(chunk_o, "mamba2_prefill_output_config",
                              return_value=dict(BK=bk, BV=bv, num_warps=warps, num_stages=stages)):
                return dict(us=measure([run_output], args.repetitions, args.samples))

    return (requests, chunk_size, chunks, model.heads, model.state_dim, model.head_dim), run


def restore_case(model, device, tasks, segments_per_task):
    from logssms.kernel.linear_attention import logstate

    pool, logs, works = make_pool(model, device, 16, tasks * segments_per_task, 2 * tasks)
    chains = [
        (source, [(slot, 0, 16) for slot in logs[i * segments_per_task:(i + 1) * segments_per_task]], out)
        for i, (source, out) in enumerate(zip(works[:tasks], works[tasks:], strict=True))
    ]

    def run(config, args):
        launch = logstate.call_cuda_ffi
        with (patch.object(logstate, "construction_config", return_value=config),
              patch.object(logstate, "call_cuda_ffi") as record):
            logstate.restore_log_state_chains(pool, chains)
        # Keep the descriptors on-device before capturing the timed graph.
        launch_args = record.call_args.args
        return dict(us=measure([lambda: launch(*launch_args)], args.repetitions, args.samples))

    return (model.layers, model.heads, model.state_dim, model.head_dim, tasks, len(logs)), run


def render_tables(results):
    costs = defaultdict(lambda: defaultdict(list))
    for row in results:
        table = TABLES[row["stage"]]
        for trial in row["trials"]:
            if "us" in trial:
                costs[table, tuple(row["key"])][tuple(trial["config"])].append(trial["us"])

    tables = {table: {} for table in TABLES.values()}
    decode = defaultdict(list)
    for (table, key), values in sorted(costs.items()):
        # A common shape uses the fastest config evaluated successfully for all its models.
        model_count = max(map(len, values.values()))
        best = min((config for config in values if len(values[config]) == model_count),
                   key=lambda config: mean(values[config]))
        if table == "_MAMBA2_SM90_DECODE":
            decode[key[:-1]].append((key[-1] + 1, best))
        else:
            tables[table][key] = best
    tables["_MAMBA2_SM90_DECODE"] = {key: tuple(rows) for key, rows in decode.items()}
    return "\n\n".join(f"{name} = {pformat(table, sort_dicts=True)}" for name, table in tables.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--repetitions", type=int, default=6)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("mamba2-sm90.json"))
    parser.add_argument("--smoke-cpu", action="store_true")
    args = parser.parse_args()
    workloads = {"replay": BATCH_SIZES, "eager": BATCH_SIZES, "state": PREFILL_CASES,
                 "output": PREFILL_CASES, "restore": RESTORE_CASES}
    if args.smoke_cpu:
        for name, stage in product(args.models, args.stages):
            print(f"{name:3s} {stage:7s} {len(workloads[stage])} workloads × {len(candidates(stage, MODELS[name]))} configs")
        assert all(requests <= chunks for requests, _, chunks in PREFILL_CASES)
        compile(render_tables([]), "<tuning tables>", "exec")
        return
    if args.repetitions < 1 or args.samples < 1:
        parser.error("--repetitions and --samples must be positive")

    import torch
    from triton.compiler.errors import CompilationError
    from triton.runtime.errors import OutOfResources

    from logssms.kernel.linear_attention.tuning import is_sm90_or_newer

    device = torch.device("cuda", args.device)
    if not is_sm90_or_newer(device):
        parser.error("the sweep requires an SM90 or newer CUDA GPU")
    torch.cuda.set_device(device)
    results = []
    with torch.inference_mode():
        for name, stage in product(args.models, args.stages):
            model = MODELS[name]
            for workload in workloads[stage]:
                if stage in ("replay", "eager"):
                    key, run = decode_case(stage, model, device, workload)
                elif stage in ("state", "output"):
                    key, run = prefill_case(stage, model, device, *workload)
                else:
                    key, run = restore_case(model, device, *workload)
                trials = []
                for config in candidates(stage, model):
                    try:
                        trials.append(dict(config=config, **run(config, args)))
                    except (OutOfResources, CompilationError) as exc:
                        trials.append(dict(config=config, error=str(exc)))
                valid = [trial for trial in trials if "us" in trial]
                if not valid:
                    raise RuntimeError(f"All {stage} candidates failed for {name} {workload}: {trials[0]}")
                best = min(valid, key=lambda trial: trial["us"])
                breakdown = (f" non-flush={best['non_flush_us']:.2f} flush={best['flush_us']:.2f}"
                             if "non_flush_us" in best else "")
                print(f"{name:3s} {stage:7s} {str(workload):>14s} {best['config']} {best['us']:.2f} us{breakdown}", flush=True)
                results.append(dict(model=name, stage=stage, workload=workload, key=key, best=best, trials=trials))
                del run
    snippet = render_tables(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(
        device=torch.cuda.get_device_name(device), capability=torch.cuda.get_device_capability(device),
        results=results, tuning_py=snippet,
    ), indent=2) + "\n")
    print(snippet)


if __name__ == "__main__":
    main()
