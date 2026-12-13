# Multi-turn serving

[OASST2](oassat/README.md) and [ShareGPT](sharegpt/README.md) contain their
clients, configurations, and run records. Run each matrix on its corresponding
GPU platform.

```bash
bash scripts/multiturn.sh oassat
bash scripts/multiturn.sh sharegpt
```

Use `--dry-run` to print the server and client commands. Set `MODEL` for a
different checkpoint path and `OUT_DIR` for a fresh sweep. `ENGINES` and
`CONCURRENCIES` select subsets, and `PYTHON`, `VLLM_PYTHON`,
`FLASHSTATES_PYTHON`, `SGLANG_PYTHON`, and `SGLANG_ROOT` select the environments.

Render the archived runs from the repository root.

```bash
bash scripts/multiturn.sh plot
```

The plots are saved as PDF and PNG under `experiment/multiturn/figures/`.
The main figure compares TTFT in two side-by-side panels. Below them are the two prefix
hit-rate panels, OASST2 throughput and goodput, and ShareGPT goodput as the
TTFT threshold increases from 125 to 500 ms. The two goodput panels default to 64 concurrent
streams. The `appendix_oasst2` and `appendix_sharegpt` figures show P99 TPOT,
P99 stream ITL, and reusable prefix hit rate.

The request hit rate averages the cached fraction of the reusable prefix
across requests with a reusable prefix. The reusable prefix hit rate divides
the total cached reusable tokens by the total reusable prefix tokens.

Use `--oassat-runs` and `--sharegpt-runs` to supply alternative run directories.
Supplying only one dataset renders its appendix. TTFT, throughput, and goodput
exclude requests submitted in the first 0.5 seconds, including their later output.
Throughput and goodput count tokens emitted in the same steady-state window,
from the end of that initial period until half of the sessions finish. Goodput
counts only tokens from requests meeting the TTFT target (default 250 ms).
Use `--slo-ttft-ms` to change the target and the center of the sensitivity sweep.
