# Online analysis ablation

| Policy | Overall hit rate | Historical hit rate | Historical recompute (tokens) | P95 / P99 (tokens) | Model prefill (tokens) | Reclamation rounds |
|---|---:|---:|---:|---:|---:|---:|
| MARCONI | 94.7409% | 98.7298% | 1,179,139 | 3,648 / 32,768 | 5,197,184 | 653 |
| LogState Default | 95.6105% | 99.1971% | 745,331 | 512 / 20,224 | 4,337,824 | 15,217 |
| LogState Online | 95.9147% | 99.5042% | 460,243 | 640 / 19,667 | 4,037,232 | 14,717 |

| Policy | Peak sampled State (GiB/rank) | Final Log (GiB/rank) | Final Checkpoint (GiB/rank) |
|---|---:|---:|---:|
| MARCONI | 20.82 | 0.00 | 17.60 |
| LogState Default | 56.34 | 1.20 | 18.00 |
| LogState Online | 56.34 | 0.93 | 13.62 |
