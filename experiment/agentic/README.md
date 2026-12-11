# Agentic serving

[Claude Code](cctraces/README.md) and [FreeInference](freeinference/README.md)
contain their benchmark clients and configurations. Each client saves per-run
reports and token histories under its own `results/` directory by default.

Run each matrix on its corresponding GPU platform.

```bash
bash scripts/agentic.sh cctraces
bash scripts/agentic.sh freeinference
```

Use `--dry-run` to print the commands. Set `MODEL`, `OUT_DIR`, `ENGINES`, or
`CONCURRENCIES` to select a run, and `PYTHON`, `VLLM_PYTHON`,
`FLASHSTATES_PYTHON`, `SGLANG_PYTHON`, and `SGLANG_ROOT` to select the engines'
environments. Each point starts a fresh server.

From the repository root, draw the main figure once both datasets have
completed their runs.

```bash
bash scripts/agentic.sh plot
```

To draw the Claude Code panels before the FreeInference runs are ready:

```bash
bash scripts/agentic.sh plot --dataset cctraces
```

This creates `cctraces_summary`.

Pass `--cctraces-runs` and `--freeinference-runs` to select specific run
directories. Each group must use the same workload across engines at a given
concurrency. The plots are saved as PDF and PNG under
`experiment/agentic/figures/` by default.

The single-column `agentic_summary` figure shows trailing 64-request mean
hit rates in client submission order at the higher concurrency point. The
bottom pair shows TTFT SLO sensitivity at the higher concurrency for each dataset.
Markers at 0.1, 0.25, 1, and 5 seconds show Claude Code at C = 4 and
FreeInference at C = 8, alongside the full C = 8 and C = 16 curves, respectively.
Each curve counts requests meeting the TTFT threshold per second, from 0.5
seconds after the first submission to the final completion of requests
submitted in that interval.

For the hit-rate curves, requests with reusable prefixes contribute equally
within each window. A request's hit rate divides cached reusable tokens by
its verified reusable prefix length.
