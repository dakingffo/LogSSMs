# OASST2 tree-structured multi-turn benchmark

Run Qwen3.6-27B on **2× A800** GPUs with tensor parallelism 2. Start LogSSMs
from the repository root. Use the same context limit across engines.

```bash
MODEL=/path/to/Qwen3.6-27B
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=.:python python -m logssms \
  --model-path "$MODEL" --tensor-parallel-size 2 --cache-type logstate \
  --state-cache-dtype auto --max-seq-len-override 18432 \
  --scheduling-policy mixed --mixed-prefill-tokens 128 \
  --max-running-requests 64 --port 28300
```

Run one concurrency point per fresh server, with **16, 32, 48, or 64 trees**
and **up to 1,024 output tokens per turn**. Generation stops at EOS or at the
token limit. Keep the server's running-request cap fixed across points. Each
tree has at most one in-flight request. Four disjoint warmup trees run before
measurement by default.

```bash
C=16
PYTHONPATH=.:python python -m experiment.multiturn.oassat \
  --api logssms --base-url http://127.0.0.1:28300 --tokenizer "$MODEL" \
  --dataset oasst2 --language en --num-trees "$C" --seed 0 \
  --output-len 1024 --max-seq-len 18432 \
  --engine LogState --out-dir runs/oasst2 --name "logstate-c$C"
```

Use `--prepare-only` to freeze selected trees, tokenized suffixes, and
topological priorities in `manifest.json` without a server. The client preserves
the selected trees' branching and appends each new user suffix to its content
parent's exact prompt and generated IDs. The manifest reserves the full output
limit at every node when checking the context bound.

Other adapters are `vllm`, `sglang`, and `flashstates`. Use `--model` if the
served name differs from the tokenizer path. Enable prefix caching and
`--enable-prompt-tokens-details` on vLLM. FlashStates uses the OpenAI completions
adapter and needs token-ID input and output plus cached-token usage to appear in
the figures. Set `--engine Radix` when comparing a LogSSMs Radix server over the
same API.

Check `history.json` and `report.json` before comparing throughput or latency.
The report includes verified continuations, cached tokens that reach into prior
generations, cache hits across all input tokens, and hits relative to the exact
reusable history. Results with missing cache metadata are reported as unmeasured.

See the [shared plotting instructions](../README.md) for the combined main
figure and the OASST2 appendix. Supply completed run directories with matching
manifests at each concurrency.

## MARCONI and SGLang

MARCONI uses hybrid prefill graphs, block size 128, and a mixed prefill budget
of 128 tokens. SGLang uses mixed chunks with an 8,192-token chunk budget,
a 16,384-token prefill limit, and breakable prefill graphs capped at 2,048 tokens.
Its `extra_buffer` cache uses a tracking interval of 256. The source tree
includes the mixed-batch Mamba checkpoint fix described in the
[ShareGPT README](../sharegpt/README.md#sglang). SGLang's effective running
limit on this A800 setup is 58 requests, with the configured limit set to 64.

```bash
MODEL=/root/autodl-fs/models/Qwen3.6-27B \
  ENGINES="marconi sglang" CONCURRENCIES="16 32 48 64" \
  OUT_DIR=runs/oasst2-hybrid-mixed bash experiment/multiturn/oassat/run_all.sh
```

## Repeated peak-concurrency runs and 95% CI

Set `REPEATS=3` at peak concurrency (`C=64`) to collect three independent runs
(`-c64`, `-c64-r2`, `-c64-r3`) per engine, then summarize run-to-run `Mean ± Std`
and session-level Bootstrap 95% confidence intervals:

```bash
MODEL=/root/autodl-fs/models/Qwen3.6-27B CONCURRENCIES="64" REPEATS=3 \
  bash scripts/multiturn.sh oassat
bash scripts/multiturn.sh ci \
  --results-dir experiment/multiturn/oassat/results/qwen36-27b-a800
```

## Optional LogSSMs scheduler profile

For a separate profiling run, set these variables before launching LogSSMs.

```bash
mkdir -p /tmp/oasst2-profile
export LOGSSMS_PROFILE_SCHEDULER=1
export LOGSSMS_PROFILE_SCHEDULER_PATH=/tmp/oasst2-profile/scheduler.json
export LOGSSMS_PROFILE_FLUSH_INTERVAL=32
```

Append `--save-profile /tmp/oasst2-profile/scheduler.rank0.json` to the client
command to copy the latest flushed snapshot into the run's `profiles/` directory.
Repeat for rank 1. Graceful server shutdown writes the final rank JSONs to the
configured path. Use a fresh profile path for each run.
