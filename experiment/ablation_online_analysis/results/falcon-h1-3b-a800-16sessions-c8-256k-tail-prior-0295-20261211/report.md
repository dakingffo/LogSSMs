# Online analysis ablation

| Policy | Overall hit rate | Historical hit rate | Historical recompute (tokens) | P95 / P99 (tokens) | Model prefill (tokens) | Reclamation rounds |
|---|---:|---:|---:|---:|---:|---:|
| MARCONI | 95.0608% | 99.0742% | 869,066 | 3,584 / 23,104 | 4,881,024 | 630 |
| LogState Default | 96.1286% | 99.7570% | 228,079 | 1,465 / 5,120 | 3,825,856 | 24,816 |
| LogState Online | 96.1931% | 99.8178% | 171,039 | 1,280 / 3,520 | 3,762,032 | 24,683 |

| Policy | Peak sampled State (GiB/rank) | Final Log (GiB/rank) | Final Checkpoint (GiB/rank) |
|---|---:|---:|---:|
| MARCONI | 19.09 | 0.00 | 18.10 |
| LogState Default | 56.14 | 4.19 | 9.81 |
| LogState Online | 56.12 | 5.81 | 11.36 |

## Historical prefill recomputation by request type

Backtrack depth measures the distance from the verified common-prefix endpoint with the recorded parent to the deepest completed descendant of that prefix in the same session at the request's trace arrival. The recorded parent is available by dependency. Each row compares the same request IDs across policies.

| Request type | Requests | MARCONI (tokens) | Default (tokens) | Online (tokens) | Online tokens saved vs. Default |
|---|---:|---:|---:|---:|---:|
| Full continuation | 681 | 43,978 | 67,519 | 22,927 | +44,592 |
| Shallow revisit (1–1,023 tokens) | 154 | 445,184 | 48,624 | 56,288 | -7,664 |
| Deep revisit (≥1,024 tokens) | 41 | 379,904 | 111,936 | 91,824 | +20,112 |
