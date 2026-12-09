# Multi-turn serving

[OASST2](oassat/README.md) and [ShareGPT](sharegpt/README.md) contain their
clients, configurations, and run records.

Render the archived runs from the repository root.

```bash
PYTHONPATH=.:python python -m experiment.multiturn.plot
```

The plots are saved as PDF and PNG under `experiment/multiturn/figures/`.
The main figure compares TTFT in two side-by-side panels. Below them are the two prefix
hit-rate panels, OASST2 throughput and goodput, and ShareGPT goodput as both
SLO limits scale from 0.5× to 2×. The two goodput panels default to 64 concurrent
streams. The `appendix_oasst2` and `appendix_sharegpt` figures show P99 TPOT,
P99 stream ITL, and reusable prefix hit rate.

The request hit rate averages the cached fraction of the reusable prefix
across requests with a reusable prefix. The reusable prefix hit rate divides
the total cached reusable tokens by the total reusable prefix tokens.

Use `--oassat-runs` and `--sharegpt-runs` to supply alternative run directories.
Supplying only one dataset renders its appendix. Throughput and goodput count
tokens from the same steady-state window. Requests submitted in the initial
0.5 seconds are subject to the TPOT target. Other requests are also subject to
the 250 ms TTFT target. The default TPOT targets are 40 ms for OASST2 and 50 ms
for ShareGPT.
