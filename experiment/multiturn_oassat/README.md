# OASST2 tree-structured multi-turn benchmark

Run Qwen3.6-27B on **2× A800** GPUs with tensor parallelism 2. Start LogSSMs
from the repository root. Use the same context limit across engines.

```bash
MODEL=/path/to/Qwen3.6-27B
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=.:python python -m logssms \
  --model-path "$MODEL" --tensor-parallel-size 2 --cache-type logstate \
  --state-cache-dtype auto --max-seq-len-override 18432 \
  --max-running-requests 64 --port 28300
```

Run one concurrency point per fresh server, with **16, 32, 48, or 64 trees**
and **1,024 output tokens per turn**. Keep the server's running-request cap
fixed across points. Each tree has at most one in-flight request. Four disjoint
warmup trees run before measurement by default.

```bash
C=16
PYTHONPATH=.:python python -m experiment.multiturn_oassat \
  --api logssms --base-url http://127.0.0.1:28300 --tokenizer "$MODEL" \
  --dataset oasst2 --language en --num-trees "$C" --seed 0 \
  --output-len 1024 --ignore-eos --max-seq-len 18432 \
  --engine LogState --out-dir runs/oasst2 --name "logstate-c$C"
```

Omit `--ignore-eos` to allow natural stopping with a 1,024-token cap.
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

```bash
python -m experiment.multiturn_oassat.plot \
  --runs runs/oasst2/* --out-dir figures/oasst2
```

Supply completed run directories with matching manifests at each concurrency.
The command saves PDF and PNG versions of the hit-rate/throughput, TTFT, and
appendix figures. The light TTFT segment spans P50 to P99. The appendix shows TPOT,
client-observed ITL, and both cache-hit denominators. Tokens delivered in the same
stream event share an arrival timestamp.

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
