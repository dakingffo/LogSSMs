# ShareGPT linear multi-turn benchmark

Run Falcon-H1-34B on **2× PRO 6000** GPUs with tensor parallelism 2. Start LogSSMs
from the repository root. Use the same context limit across engines.

```bash
MODEL=/path/to/Falcon-H1-34B
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=.:python python -m logssms \
  --model-path "$MODEL" --tensor-parallel-size 2 --cache-type logstate \
  --state-cache-dtype auto --max-seq-len-override 18432 \
  --max-running-requests 64 --port 28300
```

Run one concurrency point per fresh server, with **16, 32, 48, or 64 sessions**
and **1,024 output tokens per turn**. Keep the server's running-request cap fixed
across points. Each session has at most one in-flight request.

```bash
C=16
PYTHONPATH=.:python python -m experiment.multiturn_sharegpt \
  --api logssms --base-url http://127.0.0.1:28300 --tokenizer "$MODEL" \
  --min-turns 6 --num-sessions "$C" --seed 0 \
  --output-len 1024 --ignore-eos --max-seq-len 18432 \
  --engine LogState --out-dir runs/sharegpt --name "logstate-c$C"
```

Omit `--ignore-eos` to allow natural stopping with a 1,024-token cap. The client
loads `datasets/sharegpt` through the dataset parser. By default it selects
sessions with at least six user turns in an alternating user/assistant dialogue,
with an optional initial system message. The seeded selection retains complete
sessions that fit the context bound at the full output limit. Use
`--prepare-only` to save the selected sessions and tokenized suffixes in
`manifest.json` without a server.

Use `--api vllm` or `--api sglang` for the corresponding server. FlashStates is
N/A for Falcon-H1. Use `--model` if the served name differs from the tokenizer
path. Enable prefix caching and `--enable-prompt-tokens-details` on vLLM. Set
`--engine Radix` when comparing a LogSSMs Radix server over the same API.

Each request after the first appends a newly tokenized user suffix to the
previous request's exact prompt and actual generated IDs. Before comparing
performance, check `history.json` and the report's verified continuations and
observed cache hits, including cached tokens that reach into prior generations.
Results with missing cache metadata are reported as unmeasured.

```bash
python -m experiment.multiturn_sharegpt.plot \
  --runs runs/sharegpt/* --out-dir figures/sharegpt
```

Supply completed run directories with matching manifests at each concurrency.
The command saves PDF and PNG versions of the hit-rate/throughput, TTFT, and
appendix figures. The light TTFT segment spans P50 to P99. The appendix shows TPOT,
client-observed ITL, and hit rates for all input and reusable history. Tokens
delivered in the same stream event share an arrival timestamp.
