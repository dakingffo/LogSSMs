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
  second work slot. Both work slots are reserved during setup. The interval
  includes descriptor inputs passed by those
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
LogState, 64 trees, and up to 1,024 output tokens per turn. The client stops
generation on EOS. Start the server with
`--scheduling-policy prefill-first` to exclude mixed batches while preserving
scheduler overlap. Set `LOGSSMS_PROFILE_SCHEDULER=1` before starting the server
and save the rank JSON alongside the run with the client’s `--save-profile`
option. The extractor checks that the scheduler recorded zero mixed batches.
A complete `Scheduler profile:` JSON block in `server.log` also works.

```bash
PYTHONPATH=.:python python -m experiment.multiturn_oassat \
  --api logssms --base-url http://127.0.0.1:28300 --tokenizer "$MODEL" \
  --dataset oasst2 --language en --num-trees 64 --seed 0 \
  --output-len 1024 --max-seq-len 18432 --engine LogState \
  --out-dir experiment/multiturn_oassat --name logstate-c64 \
  --save-profile /tmp/oasst2-profile/scheduler.rank0.json
```

Set `MODEL` to the Qwen3.6-27B checkpoint and use the server's profile path.

```bash
RUN_DIR=experiment/multiturn_oassat/logstate-c64
PYTHONPATH=.:python python -m experiment.microbenchmark.extract_main_exp_overhead \
  --run-dir "$RUN_DIR"
```

Set `RUN_DIR` to the completed run directory. The extractor compares each child
prompt with the exact parent prompt and generated token IDs, and records
admission hits. It reads CUDA event durations from the retained pure decode and
pure prefill batches in `engine_forward` on the selected rank. It reports total
forward, model execution or graph replay, graph input and metadata preparation,
sampling, and output copy when those stages were recorded. Pure decode totals
are also grouped by logical batch size, padded size, and graph use.

The total GPU interval begins inside Engine forward, after the scheduler's
pre-forward stream dependency. It includes forward, sampling, output copy, and
any contention within that interval. Stage percentiles describe individual
stage samples and should be read independently. A GPU timeline is needed to
identify which decode forwards overlapped reconstruction on another stream.

Scheduler samples are matched against measured request tags to omit the client
warmup. The latest primary-rank snapshot is preferred. `request.*` stages are
exclusive per request attempt, `schedule.*` stages are exclusive per scheduling
iteration, and `prepare.*` and `process.*` are host timings per batch.
Insertion, eviction, merging, and descriptor work currently lack individual
samples. The JSON lists those percentiles as unavailable and preserves broader
timings such as allocation and cache preparation. With a missing profiler
snapshot, `main_exp_overhead.json` still records the prefix audit and leaves
GPU and CPU timings empty. The mixed batch count is unavailable if the profile
omits it.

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
