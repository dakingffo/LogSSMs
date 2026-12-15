# Online analysis ablation

Compare MARCONI and LogState's Default, Online with fixed $k=2$, and full Online
eviction policies on recorded workloads using the production scheduler and allocator on CPU.

```bash
bash scripts/ablation_online_analysis.sh
```

The default Claude Code case uses Falcon-H1-3B's BF16 cache layout (`--state-cache-dtype auto`) at
TP=2 on 2 × NVIDIA A800-SXM4-80GB (`memory_ratio=0.9`, 62.00 GiB of cache budget
per rank), with 16-token LogState granularity and a hit half-life of 1024 admissions.
Default and Online share the production tail-hit prior of 2.95%.
MARCONI uses `block_size=128` and `bootstrap_multiplier=5`. It selects the first 16
complete sessions in trace order whose requests all fit within 262,144 tokens including
output, and replays them with up to 8 concurrent open sessions (`tree_count=16`,
`tree_concurrency=8`, opening the next session as soon as an active session completes,
including subagent requests, with an independent server limit of 64 running requests).

The client replays the trace's within-session overlap. Each request waits for its
parent's final reply and for the replies to requests in the same session that
finished before its recorded arrival. Requests whose recorded API intervals
overlap can be in flight together. The replay uses the timestamps to recover
these constraints and runs the scheduler without wall-clock delays. Prompt and
output token IDs are reconstructed from the
[public Claude Code trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126),
with recorded output lengths and EOS ignored. The replay verifies reusable
prefix lengths and all policies use the same trace and release rules. LogState
enables hit materialization.

The main figure (`online_analysis`) keeps the MARCONI, Default, and Online comparison
and shows cumulative historical prefill
recomputation and a breakdown by revisit depth. The separate heatmap
(`revisit_density`) aligns requests across policies in Default admission order.
Both plots distinguish State misses with matching KV from misses of both KV
and State. Each heatmap column groups up to 16 requests in 1,000-token bins. Color intensity
shows the number of requests in each bin, and color widths show the share of
recomputed tokens from each source.
The report includes overall and historical hit rates, recomputed
historical tokens, P95 and P99 recomputation, total prefill tokens, and
reclamation rounds. The summary also records the peak requests in flight in a
single session, including requests queued for admission.

The appendix figure (`appendix_online_decomposition`) adds Online ($k=2$).
This policy learns the per-chain amplitude $A_c$ and tail probability
$p_{\mathrm{tail}}$ with the exponent fixed at 2. Full Online also fits $k_t$.
Replay JSON files record the number of capacity reclaim calls, executed tree
and active log materializations, leaf evictions, and leaves materialized and
then evicted during the same allocation retry sequence. Hit-triggered
materialization and checkpoint-only merges are outside these reclaim counters.

The summary pairs historical prefill recomputation by request ID across
policies. Backtrack depth measures the distance from the verified
common-prefix endpoint with the recorded parent to the deepest completed
descendant of that prefix in the same session at the request's trace arrival.
The recorded parent is available by dependency. Shallow revisits have a depth below
1,024 tokens. Deep revisits have a depth of at least 1,024 tokens.
Requests without reusable history are excluded from this breakdown. The JSON
summary includes each group's KV and state gaps and the number of requests
with less, equal, or more recomputation under Online than under Default.

The trace is read from `datasets/cc-traces-weka-062126/traces.jsonl`. Results
are written to `experiment/ablation_online_analysis/results/<timestamp>/`.
Each run saves its case, selected session IDs, trace checksum, per-policy logs,
and reports. Set `PYTHON` to choose an interpreter.

Each replay logs a heartbeat every 30 wall-clock seconds with the completion
count, pending queue head, and current timed operation. Each policy's
`*-timings.jsonl` records admission and reclamation planning call starts and
durations. A Python stack dump is emitted if the heartbeat thread is blocked
for two intervals. Use `--heartbeat-seconds` to change the interval.

Use `--resume` to reuse finished reports with the same trace mode and rerun
missing policies. Use `--plot-only` to plot completed historical runs.

```bash
bash scripts/ablation_online_analysis.sh --resume --out experiment/ablation_online_analysis/results/<run>
bash scripts/ablation_online_analysis.sh --plot-only --out experiment/ablation_online_analysis/results/<run>
bash scripts/ablation_online_analysis.sh --plot-only --appendix-only --out experiment/ablation_online_analysis/results/<run>
```

## Online hyperparameter sensitivity

The one-at-a-time sweep changes the hit half-life, sampling window, exponent cap,
prior exposure, or tail-hit pseudo-count around the saved Online configuration.
It reuses the verified Online, Default, and fixed-exponent anchors and checks
every point against the same session IDs, trace digest, and token-level history.
The runner saves individual replay JSONs and a summary with shallow and deep
revisit totals under `hyperparam_sweep/`. The figure
`appendix_online_hyperparams.{pdf,png}` is saved next to the anchors.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=python:. python -m experiment.ablation_online_analysis.run_hyperparam_sweep --workers 4
CUDA_VISIBLE_DEVICES="" PYTHONPATH=python:. python -m experiment.ablation_online_analysis.run_hyperparam_sweep --plot-only
```

Use `--result-dir` to point to another verified run. The runner reuses existing
point JSONs after checking their settings and workload. Plot-only mode requires
all points to be present.
