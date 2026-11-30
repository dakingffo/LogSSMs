"""Measure isolated full-model forwards and recurrent-state construction."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from logssms.cache import LogStateCacheConfig, MHALogStatePool
from logssms.core import Batch, Request, SamplingParams
from logssms.distributed import DistributedInfo
from logssms.engine import Engine, EngineConfig
from logssms.kernel.linear_attention.logstate import restore_log_state_chains
from logssms.scheduler.prefill import PendingRequest, PrefillAdder, PrefillManager
from logssms.scheduler.table import TableManager
from logssms.utils import load_model_config

DEFAULT_OUT = Path("experiment/microbenchmark/results")
METRICS = ("prefill", "decode", "parallel_construction")


@dataclass(frozen=True)
class BenchmarkConfig(EngineConfig):
    rendezvous: str = ""
    max_prefill_tokens: int = 8192

    @property
    def distributed_addr(self) -> str:
        return self.rendezvous


class Workload:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.cache = engine.cache_manager
        self.table = TableManager(engine.config.max_running_req, engine.page_table)
        self.prefill_manager = PrefillManager(self.table.token_pool)
        self.rng = torch.Generator(device="cpu").manual_seed(521)
        self.uid = 0

    def prompt(self, length: int) -> torch.Tensor:
        vocab_size = self.engine.config.model_config.vocab_size
        ids = torch.randint(vocab_size, (length,), generator=self.rng, dtype=torch.int32)
        # Unique first tokens keep isolated full prefills cold.
        if self.uid >= vocab_size:
            raise ValueError("Too many requests for unique first tokens")
        ids[0] = self.uid
        return ids

    def admit(self, ids: torch.Tensor, output_len: int, active: list[Request]) -> Request:
        pending = PendingRequest(self.uid, ids, SamplingParams(max_tokens=output_len, ignore_eos=True))
        self.uid += 1
        admission = self.cache.begin_prefill_admission(
            tuple((req, req.remain_len) for req in active), (),
        )
        adder = PrefillAdder(len(ids), self.cache, self.table, admission)
        req = adder.try_add_one(pending)
        if req is None:
            raise RuntimeError(f"Could not admit benchmark request: {adder.rejection_reason}")
        return req

    def timed(self, operation):
        # Finish setup and any maintenance before starting the isolated interval.
        torch.cuda.synchronize(self.engine.device)
        if self.engine.config.tp_info.size > 1:
            dist.barrier(group=self.engine.tp_cpu_group)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(self.engine.stream)
        result = operation()
        end.record(self.engine.stream)
        end.synchronize()
        return result, start.elapsed_time(end)

    def forward(self, batch: Batch, *, measure: bool = False) -> float | None:
        inputs = self.engine.prepare_batch(batch, self.cache)
        batch.input_ids = self.table.token_pool[inputs.input_tuple]
        if measure:
            output, elapsed = self.timed(lambda: self.engine.forward_batch(batch, inputs.sample_args))
        else:
            output = self.engine.forward_batch(batch, inputs.sample_args)
            elapsed = None
        self.prefill_manager.advance_for_next_schedule(self.engine.ctx, inputs, output)
        output.copy_done_event.synchronize()
        for i, req in enumerate(batch.reqs):
            req.complete_n(1)
            req.append_host(output.next_tokens_cpu[i:i + 1])
            if batch.is_prefill or not req.can_decode:
                self.cache.cache_req(req, finished=not req.can_decode)
            if not req.can_decode:
                self.table.free(req.table_idx)
        return elapsed

    def construction(self, length: int, warmup: int, iters: int) -> tuple[dict, list[float]]:
        # Two generated tokens leave the first one in a complete cached granule.
        prompt = self.prompt(length - 1)
        seed = self.admit(prompt, 2, [])
        self.forward(Batch([seed], "prefill"))
        self.forward(Batch([seed], "decode"))
        history = seed.input_ids
        ids = torch.cat((history, torch.tensor([1], dtype=torch.int32)))
        common = next(
            (i for i, (left, right) in enumerate(zip(history.tolist(), ids.tolist())) if left != right),
            len(history),
        )
        continuation = self.admit(ids, 1, [])
        cached = continuation.prefix_cached_len
        if common != length + 1 or cached != length or cached <= len(prompt):
            raise RuntimeError(
                f"Expected reuse through the first generated token at {length}; "
                f"prompt={len(prompt)}, common_prefix={common}, admitted_cache={cached}"
            )

        pool = self.engine.linear_state
        assert isinstance(pool, MHALogStatePool)
        recovery = continuation.cache_handle.recovery
        logs = [(entry.slot, 0, entry.end - entry.begin) for entry in recovery.logs]
        if not logs:
            raise RuntimeError(f"Expected a log recovery chain at context {length}")
        audit = {
            "seed_prompt_tokens": len(prompt),
            "seed_generated_tokens": len(history) - len(prompt),
            "common_prefix_tokens": common,
            "admitted_cached_tokens": cached,
            "cached_generated_tokens": cached - len(prompt),
            "log_segments": len(logs),
            "replayed_tokens": sum(end - begin for _, begin, end in logs),
            "has_base_checkpoint": recovery.base_checkpoint_slot is not None,
        }
        if self.engine.config.tp_info.is_primary():
            print(f"Context {length} verified reuse: {json.dumps(audit)}", flush=True)
        slots = pool.reserve(works=2)
        if slots is None:
            raise RuntimeError("Could not reserve two temporary construction work states")
        work, destination = slots[2]
        deps = [slot for slot, _, _ in logs]
        if recovery.base_checkpoint_slot is not None:
            deps.append(recovery.base_checkpoint_slot)
        pool.wait_slots_on_current_stream(deps)
        chains = [(recovery.base_checkpoint_slot, logs, work)]

        def construct() -> None:
            restore_log_state_chains(pool, chains)
            pool.copy_states([work], [destination])

        try:
            samples = [self.timed(construct)[1] for _ in range(warmup + iters)]
        finally:
            pool.release_slots([work, destination])
        self.forward(Batch([continuation], "prefill"))
        return audit, samples[warmup:]

    def run_length(self, length: int, args: argparse.Namespace) -> tuple[dict, list[list[float]]]:
        audit, construction = self.construction(length, args.warmup, args.iters)
        prefills, decodes = [], []
        for _ in range(args.warmup + args.iters):
            reqs = []
            for row in range(args.decode_bs):
                req = self.admit(self.prompt(length), 2, reqs)
                if req.cached_len != 0:
                    raise RuntimeError("Expected a cold full-model prefill")
                elapsed = self.forward(Batch([req], "prefill"), measure=row == 0)
                if row == 0:
                    assert elapsed is not None
                    prefills.append(elapsed)
                reqs.append(req)
            if any(req.cached_len != length or req.extend_len != 1 for req in reqs):
                raise RuntimeError("Invalid decode context or input width")
            elapsed = self.forward(Batch(reqs, "decode"), measure=True)
            assert elapsed is not None
            decodes.append(elapsed)
        return audit, [prefills[args.warmup:], decodes[args.warmup:], construction]


def latency_stats(samples: list[float]) -> dict:
    return {
        "p50_ms": median(samples),
        "p99_ms": quantiles(samples, n=100, method="inclusive")[-1] if len(samples) > 1 else samples[0],
        "samples_ms": samples,
    }


@torch.inference_mode()
def run_rank(rank: int, args: argparse.Namespace, rendezvous: str) -> None:
    pretrained = load_model_config(args.model_path)
    dtype = getattr(pretrained, "dtype", None) or getattr(pretrained, "torch_dtype", None) or torch.bfloat16
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    state_dtype = None if args.state_cache_dtype == "auto" else getattr(torch, args.state_cache_dtype)
    config = BenchmarkConfig(
        model_path=args.model_path,
        tp_info=DistributedInfo(rank, args.tp_size),
        dtype=dtype,
        state_cache_dtype=state_dtype,
        cache_type="logstate",
        cache_config=LogStateCacheConfig(enable_hit_materialization=False),
        max_running_req=args.decode_bs,
        max_seq_len_override=max(args.lengths) + 3,
        memory_ratio=args.memory_ratio,
        use_dummy_weight=args.dummy_weight,
        cuda_graph_bs=[],
        rendezvous=rendezvous,
    )
    engine = Engine(config)
    try:
        if engine.max_seq_len < config.max_seq_len:
            raise RuntimeError(f"Cache supports {engine.max_seq_len} tokens; need {config.max_seq_len}")
        if args.state_cache_dtype == "auto" and config.state_dtype != torch.float32:
            raise RuntimeError(f"Expected auto state cache dtype to resolve to FP32, got {config.state_dtype}")
        workload = Workload(engine)
        results = []
        for length in args.lengths:
            audit, samples = workload.run_length(length, args)
            # One observation per iteration, taking the slowest rank's interval.
            timings = torch.tensor(samples, dtype=torch.float64, device="cpu")
            dist.all_reduce(timings, op=dist.ReduceOp.MAX, group=engine.tp_cpu_group)
            row = {"context_length": length, "prefix_reuse": audit}
            row.update({name: latency_stats(values) for name, values in zip(METRICS, timings.tolist(), strict=True)})
            results.append(row)

        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            path = args.out_dir / "kernel_microbench.json"
            path.write_text(json.dumps({
                "model": args.model_path,
                "device": torch.cuda.get_device_name(engine.device),
                "tp_size": args.tp_size,
                "dummy_weight": args.dummy_weight,
                "model_dtype": str(engine.dtype).removeprefix("torch."),
                "state_cache_dtype_requested": args.state_cache_dtype,
                "state_cache_dtype": str(engine.linear_state.state_dtype).removeprefix("torch."),
                "granularity": config.page_size,
                "prefill_bs": 1,
                "decode_bs": args.decode_bs,
                "construction_chains": 1,
                "cuda_graphs": False,
                "warmup": args.warmup,
                "iters": args.iters,
                "results": results,
            }, indent=2) + "\n", encoding="utf-8")
            print(path, flush=True)
    finally:
        engine.shutdown()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", "--model", required=True)
    parser.add_argument("--tp-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--lengths", default="1024,2048,4096,8192")
    parser.add_argument("--decode-bs", type=int, default=1)
    parser.add_argument("--state-cache-dtype", choices=("auto", "float32", "bfloat16", "float16"), default="auto")
    parser.add_argument("--dummy-weight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--memory-ratio", type=float, default=0.85)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        args.lengths = sorted(set(int(value) for value in args.lengths.split(",")))
    except ValueError:
        parser.error("--lengths must be a comma-separated list of integers")
    granularity = LogStateCacheConfig().granularity
    if any(length <= 0 or length % granularity for length in args.lengths):
        parser.error(f"--lengths must be positive multiples of {granularity}")
    if args.decode_bs < 1 or args.iters < 1 or args.warmup < 0 or not 0 < args.memory_ratio <= 1:
        parser.error("Require positive decode batch size and iterations, nonnegative warmup, and 0 < memory ratio <= 1")
    if torch.cuda.device_count() < args.tp_size:
        parser.error(f"Need {args.tp_size} visible CUDA device(s)")

    with TemporaryDirectory(prefix="logssms-microbench-") as directory:
        rendezvous = (Path(directory) / "gloo").as_uri()
        if args.tp_size == 1:
            run_rank(0, args, rendezvous)
        else:
            mp.spawn(run_rank, args=(args, rendezvous), nprocs=args.tp_size)


if __name__ == "__main__":
    main()
