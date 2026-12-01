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
  --lengths 1024,2048,4096,8192 --warmup 3 --iters 10
```

`auto` resolves to FP32 for these Qwen checkpoints. For each context length
`L`, the harness prefills an `L-1` token prompt and samples one token. It
extends the prompt with that token and uses a second prefill to cache the
complete `L`-token prefix. The subsequent request extends both real generated
IDs with a suffix. The harness checks the exact token prefix and requires
admission to hit `L` cached tokens, including the first generated token.
The JSON records the hit and the number of log segments and tokens replayed.

- **Prefill** clocks a full cold forward of `L` new tokens at batch size 1.
- **ParallelConstructionKernel** clocks one call to `restore_log_state_chains`
  on the verified recovery chain, followed by one `copy_states` call into a
  second work slot. Both work slots are reserved during setup. The interval
  includes descriptor inputs passed by those
  wrappers. Hit materialization is disabled to preserve the measured chain.

CUDA events enclose eager Engine prefills (including greedy sampling and output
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

Run [OASST2 multi-turn serving](../multiturn_oassat/README.md) on 2× A800
GPUs with TP=2, LogState16, 64 trees, and up to 1,024 output tokens per turn.
The client stops generation on EOS. The serving script enables mixed scheduling
with a 128-token mixed prefill budget and an 8,192-token prefill budget. It
shuts down the server after all requests complete and then extracts the final
rank profiles.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash experiment/microbenchmark/run_serving.sh /path/to/Qwen3.6-27B
```

Scheduler profiling is enabled with `LOGSSMS_PROFILE_SCHEDULER=1`.
The script passes `--profile-flush-interval 0` to write the profile only at
graceful shutdown. For periodic cumulative snapshots on a separate run, pass
`--profile-flush-interval N` with a positive number of AR forwards. With no
flag, the server reads `LOGSSMS_PROFILE_FLUSH_INTERVAL` and defaults to 0.
Set `LOGSSMS_PROFILE_SCHEDULER_PATH` to save rank JSON files.

To re-extract a completed run, pass the directory containing `report.json`
and `history.json`. A complete `Scheduler profile:` JSON block in
`server.log` is also accepted.

```bash
PYTHONPATH=.:python python -m experiment.microbenchmark.extract_main_exp_overhead \
  --run-dir "$RUN_DIR"
```

Set `RUN_DIR` to the completed run directory. The extractor compares each child
prompt with the exact parent prompt and generated token IDs, and records
admission hits. It reads CUDA event durations from pure decode and pure prefill
batches in `engine_forward` on the selected rank. The GPU panel shows **Total
forward**, **Prepare** (graph input copy, attention metadata, and linear
metadata), and **Graph replay** for pure decode. Prepare and Graph replay use
graph batches. The JSON also retains the pure prefill total and groups pure
decode totals by logical batch size, padded size, and graph use. The report
records the mixed batch count separately.

The total GPU interval begins inside Engine forward, after the scheduler's
pre-forward stream dependency. It includes forward, sampling, output copy, and
any contention within that interval. Stage percentiles describe individual
stage samples and should be read independently. A GPU timeline is needed to
identify which decode forwards overlapped reconstruction on another stream.

Scheduler samples are matched against measured request tags to omit client
warmup. The CPU panel reports **Match request** (match and handle
initialization per admission attempt), **Allocate and evict** (allocation and
cache preparation per batch), and **Process output** (AR result handling per
batch). The extractor adds the component times within each sample before
computing the percentiles. With a missing profiler snapshot,
`main_exp_overhead.json` still records the prefix audit.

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
