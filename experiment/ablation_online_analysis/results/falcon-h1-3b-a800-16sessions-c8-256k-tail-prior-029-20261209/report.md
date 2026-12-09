# Online analysis ablation

| Policy | Overall hit rate | Historical hit rate | Historical recompute (tokens) | P95 / P99 (tokens) | Model prefill (tokens) | Reclamation rounds |
|---|---:|---:|---:|---:|---:|---:|
| MARCONI | 95.0608% | 99.0712% | 862,211 | 3,584 / 23,104 | 4,881,024 | 630 |
| LogState Default | 96.1548% | 99.7836% | 200,899 | 832 / 3,904 | 3,799,888 | 16,344 |
| LogState Online | 96.2282% | 99.8582% | 131,651 | 896 / 3,456 | 3,727,408 | 16,714 |

| Policy | Peak sampled State (GiB/rank) | Final Log (GiB/rank) | Final Checkpoint (GiB/rank) |
|---|---:|---:|---:|
| MARCONI | 19.09 | 0.00 | 18.10 |
| LogState Default | 56.27 | 2.53 | 9.81 |
| LogState Online | 56.27 | 3.69 | 10.41 |

## Historical prefill recomputation by request type

Backtrack depth is the distance from the end of the parent’s prompt and generated output to the verified common-prefix endpoint. Requests without reusable history are excluded. Each row compares the same request IDs across policies.

| Request type | Requests | MARCONI (tokens) | Default (tokens) | Online (tokens) | Online tokens saved vs. Default |
|---|---:|---:|---:|---:|---:|
| Full continuation | 679 | 43,779 | 55,907 | 22,915 | +32,992 |
| Shallow revisit (1–1,023 tokens) | 155 | 449,792 | 38,272 | 46,512 | -8,240 |
| Deep revisit (≥1,024 tokens) | 34 | 368,640 | 106,720 | 62,224 | +44,496 |
