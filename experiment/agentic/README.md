# Agentic serving

[Claude Code](cctraces/README.md) and [FreeInference](freeinference/README.md)
contain their benchmark clients and configurations. Each client saves per-run
reports and token histories under its own `results/` directory by default.

From the repository root, draw the figures once both datasets have completed
runs at their two concurrency points.

```bash
PYTHONPATH=.:python python -m experiment.agentic.plot
```

Pass `--cctraces-runs` and `--freeinference-runs` to select specific run
directories. Each group must use the same workload across engines at a given
concurrency. The plots are saved as PDF and PNG under
`experiment/agentic/figures/` by default.

- `agentic_summary` is a single-column figure. The upper and middle panels
  show the trailing 64-request mean hit rate in client submission order at
  the higher concurrency point. The bottom pair shows TTFT P50, P90, and P99
  at both concurrency points for each dataset.
- `appendix_throughput` shows total throughput and goodput in requests/s at
  both concurrency points.

For the hit-rate curves, requests with reusable prefixes contribute equally
within each window. A request's hit rate divides cached reusable tokens by
its verified reusable prefix length. Throughput and goodput use the interval
from first submission to last completion. Goodput counts requests that meet
the 250 ms TTFT and 40 ms mean TPOT targets. One-token responses are evaluated
against TTFT. Use `--slo-ttft-ms` and `--slo-tpot-ms` to set other targets.
