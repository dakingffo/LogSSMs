# Granularity ablation

Compare LogState storage granularities $g \in \{16, 32, 64\}$ across concurrencies
$C \in \{16, 32, 48, 64\}$ on the exact Platform A (\texttt{Qwen3.6-27B}, 2×A800-SXM4-80GB,
TP=2, FP32 state, 44.27 GiB/rank unified frame pool) OASST2 workloads from Section 5.2.

```bash
bash scripts/ablation_granularity.sh --out experiment/apendix_ablation_granularity/results/qwen36-27b-a800-c16-64
```

Each concurrency $C \in \{16, 32, 48, 64\}$ replays the recorded Section 5.2 OASST2
history from `experiment/multiturn/oassat/results/qwen36-27b-a800/logstate-c{C}/history.json`
($16, 32, 48, 64$ trees; $156, 305, 460, 614$ requests) under identical per-rank cache
capacity (`47,533,522,944` bytes = `44.27 GiB/rank`, corresponding to `90,663` 512 KiB frames
at $g=16$, `45,331` 1 MiB frames at $g=32$, and `22,665` 2 MiB frames at $g=64$), with
`state_cache_dtype=float32`, online analysis, and hit-time materialization enabled.

The two-panel figure plots (a) request-level prefix hit rate (unweighted mean over
continuations) and (b) historical prefix hit rate (token-weighted over continuations)
against concurrency $C$.

To redraw an existing complete run from its request-level reports:

```bash
bash scripts/ablation_granularity.sh --plot-only --out experiment/apendix_ablation_granularity/results/qwen36-27b-a800-c16-64
```
