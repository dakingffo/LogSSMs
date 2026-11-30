# Section 5.4 microbenchmarks

Run the commands from the repository root in the LogSSMs Python environment.
The default output directory is `experiment/microbenchmark/results`.

## Step 1 · Isolated GPU latencies

On 2× A800 GPUs, use the Qwen3.6-27B checkpoint configuration and TP=2.

```bash
export CUDA_HOME=/home/daking/.conda/envs/daking
export PATH="$CUDA_HOME/bin:$PATH"
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=.:python LOGSSMS_PROFILE_SCHEDULER=0 \
  conda run --no-capture-output -n daking python -m experiment.microbenchmark.run_kernel_microbench \
  --model-path /path/to/Qwen3.6-27B --tp-size 2 --dummy-weight --state-cache-dtype auto \
  --lengths 1024,2048,4096,8192 --decode-bs 1 --warmup 3 --iters 10
```

`auto` resolves to FP32 for these Qwen checkpoints. For each context length
`L`, the harness sends an `L-1` token prompt and samples two tokens with the
Engine. It appends both generated IDs and a suffix to the exact prompt IDs,
checks the common prefix, and requires admission to hit `L` cached tokens,
including the first generated token. The JSON records the observed hit and
the number of log segments and tokens replayed.

- **Prefill** clocks a full cold forward of `L` new tokens at batch size 1.
- **Decode** clocks one full forward at `--decode-bs` with `L` cached tokens
  and one new token per row. Setup prefills supply the actual sampled inputs.
- **ParallelConstructionKernel** clocks one call to `restore_log_state_chains`
  on the verified recovery chain, followed by one `copy_states` call into a
  second work slot. The interval includes descriptor inputs passed by those
  wrappers. Hit materialization is disabled to preserve the measured chain.

CUDA events enclose eager Engine forwards (including greedy sampling and output
copy) or the two construction calls. Admission, batch preparation, request
finalization, and JIT warmup are outside the reported samples. Each TP sample
uses the maximum rank latency. `kernel_microbench.json` contains raw samples,
medians and interpolated P99s in milliseconds.

For a local smoke test with Qwen3.5-2B, reuse the CUDA environment above.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:python LOGSSMS_PROFILE_SCHEDULER=0 \
  conda run --no-capture-output -n daking python -m experiment.microbenchmark.run_kernel_microbench \
  --model-path /home/daking/models/huggingface/Qwen3.5-2B --tp-size 1 \
  --dummy-weight --state-cache-dtype auto --lengths 1024 --warmup 1 --iters 2 \
  --out-dir /tmp/logssms-microbench-smoke
```

## Step 2 · Concurrent serving overhead

Use a completed [OASST2 multi-turn run](../multiturn_oassat/README.md) with
LogState, 64 trees, and 1,024 output tokens per turn. To include CPU stages,
set `LOGSSMS_PROFILE_SCHEDULER=1` before starting the server and save the
rank JSON alongside the run with the client’s `--save-profile` option.
A complete `Scheduler profile:` JSON block in `server.log` also works.

```bash
RUN_DIR=experiment/multiturn_oassat/logstate-c64
PYTHONPATH=.:python python -m experiment.microbenchmark.extract_main_exp_overhead \
  --run-dir "$RUN_DIR"
```

Set `RUN_DIR` to the completed run directory. The extractor audits the exact
parent prompt and generated token IDs against each child and records admission
hits. It computes TPOT using the report’s first-token-to-DONE interval divided by
the number of inter-token intervals, and ITL from consecutive observed token
timestamps. Requests with at least two generated tokens contribute. Stream
events carrying several tokens can yield zero ITLs. These client observations
include contention from any concurrent LogState maintenance during the run.

Scheduler samples are matched against measured request tags to omit the client
warmup. The latest primary-rank snapshot is preferred. `request.*` stages are
exclusive per request attempt, `schedule.*` stages are exclusive per scheduling
iteration, and `prepare.*` and `process.*` are host timings per batch.
Insertion, eviction, merging, and descriptor work currently lack individual
samples. The JSON lists those percentiles as unavailable and preserves broader
timings such as allocation and cache preparation. A missing profiler snapshot
still produces `main_exp_overhead.json` with Decode statistics.

## Plot and tables

```bash
PYTHONPATH=.:python python -m experiment.microbenchmark.plot \
  --kernel-json experiment/microbenchmark/results/kernel_microbench.json \
  --overhead-json experiment/microbenchmark/results/main_exp_overhead.json
```

Omit `--overhead-json` for the isolated GPU figure and table. The plot writes
`microbenchmark.pdf` and `microbenchmark.png`. The P50/P99 kernel and optional
P50/P95/P99 serving tables are saved as `microbenchmark_table.md` and
`microbenchmark_table.tex`.
