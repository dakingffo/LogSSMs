# Memory budget ablation

Replay FreeInference on CPU with
Qwen3.5-4B's cache layout on 2 × RTX PRO 6000 (TP=2). The replay selects the
first 32 complete sessions in trace order that fit within 256K tokens,
keeps 16 sessions open concurrently, and uses 16-token LogState granularity.
It reconstructs token identities from the public trace, preserves recorded
output lengths and within-session overlap, and checks the token-level common
prefix against the parent's prompt and generated tokens. All runs use the
same 1,648 requests, with 1,611 verified parent edges and 1,481 edges that
reuse parent output tokens.

LogState Online and FlashStates are replayed at memory ratios 0.3 to 0.9 in steps of 0.1. A ratio of
0.9 corresponds to 329,476 frames of 256 KiB per rank (80.44 GiB). Each 0.1
step changes the cache budget by 9.405 GiB per rank. Default is replayed at
0.9 for the Checkpoint spacing reference. Panel (a) displays
ratios 0.4 through 0.9. The JSON reports retain all seven budgets.
Panels (b) and (c) show two matched prefixes at 0.5, 0.7 and 0.9. Each Online
interval is plotted at the first of these budgets where it appears.
The fitted blue lines use the displayed Online intervals. Gray circles show
the full 0.9 Default layouts, with a reference slope of one for $k=2$.

```bash
bash scripts/ablation_memory_sweep.sh
bash scripts/ablation_memory_sweep.sh --flashstates-only
bash scripts/ablation_memory_sweep.sh --plot-only
```

The script reads `datasets/freeinference/2026-09-01.jsonl.zst`. It prepares the
derived replay history in `.cache/`, and writes per-run JSON reports, logs,
`summary.json`, and `memory_sweep.{pdf,png}` to `results/`. `--plot-only`
regenerates the figure from the archived reports and prepares the replay
history if needed. Set `PYTHON` to choose an interpreter.

## FlashStates cache replay

The two drivers use the same client, trace, and cache bytes per rank.
Panel (a) sums the positive difference between the verified reusable prefix
length and the cache hit at **first admission** for each request. Its shaded
areas decompose LogState only. Repeated computation following preemption is
reported separately in `flashstates.preemption_replay_tokens`.

LogState runs its production CPU scheduler and allocator. The FlashStates
driver imports the [pinned cache implementation](https://github.com/FutureMLS-Lab/vllm/tree/3cfd432cd83a54a5e538cad7b090e56c27a870f9/vllm/v1/core)
used in the FreeInference serving run. It reuses block hashing, the KV and
Mamba cache managers, frontier checkpoints, GreedyDual-Size eviction, and
the scheduler's aligned chunk split. A synchronous FCFS loop drives chunked
prefill, one-token decode, preemption and readmission. Each 9 MiB block
covers eight layers, with one attention group and three recurrent groups.
The pool rounds down to whole blocks and reserves one null block.

The driver models the 60 s leaf idle rule using a virtual clock. Each step
adds the archived C=16 median inter-token interval (12.493107 ms) and the
FlashStates cost estimate for scheduled prefill tokens. This clock only ages
cache entries. Session release follows trace overlap and parent completion.
GPU execution, asynchronous pipeline timing and network delays are omitted.

On first use the driver downloads the files listed in
`experiment/utils/cpu_replay/flashstates/sources.sha256` from the pinned
revision and checks their hashes before import. For offline replay, set
`FLASHSTATES_SOURCE` to the checkout's `vllm/` directory. The default source
cache is `~/.cache/logssms/flashstates/<revision>/`. Use `--flashstates-only`
to retain existing LogState reports.

### Check against the C=16 serving run

With the archived serving history available locally, run from the repository root:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=python:. python -m experiment.ablation_memory_sweep.run_memory_sweep \
  0.9 --mode flashstates --calibrate experiment/agentic/freeinference/results/flashstates-c16/history.json
```

This separate check uses the measured FlashStates capacity (9,053 blocks per
rank). It verifies request IDs, lengths and reusable prefixes and compares
hits after replay. At that capacity, 1,643 of 1,648 hit lengths match and
five differ by one 576-token block. The simulated historical miss count is
139,881 tokens versus 140,457 measured. The figure uses equal byte budgets
for both policies at every ratio. Only the measured capacity has a serving
cross-check.

## Extrapolated cache budgets

After the standard sweep, run `bash scripts/ablation_memory_sweep.sh --extrapolate`
to compare both policies at three larger CPU-only budgets. The multipliers
1.0, 1.1 and 1.2 extend the same affine budget formula by 9.405 GiB per
step from 0.9, giving 89.84, 99.25 and 108.65 GiB of cache per rank.
These are simulated capacities. They do not set a server memory utilization
above 100%. The paper figure uses memory ratios from 0.4 to 1.2 on the x-axis
and keeps the original Checkpoint examples at 0.5, 0.7 and 0.9. Reports and figures are written under
`results/extrapolated/`. To replot them without rerunning the sweep:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=python:. python -m experiment.ablation_memory_sweep.plot_memory_sweep --extrapolate
```

A separate FlashStates control allocates 183.89 GiB per rank in the CPU
model. It checks for zero capacity evictions and zero preemptions. This
control is excluded from the plotted series. All 1,648 recoverable lengths
match the 108.65 GiB run. Reproduce the control independently with

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=python:. python -m experiment.ablation_memory_sweep.run_memory_sweep \
  2.0 --mode flashstates --out experiment/ablation_memory_sweep/results/extrapolated
```
