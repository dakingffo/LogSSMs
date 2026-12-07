# Online analysis ablation

| Policy | Overall hit rate | Historical hit rate | Historical recompute (tokens) | P95 / P99 (tokens) | Model prefill (tokens) | Reclamation rounds |
|---|---:|---:|---:|---:|---:|---:|
| MARCONI | 95.0608% | 99.0712% | 862,211 | 3,584 / 23,104 | 4,881,024 | 630 |
| LogState Default | 96.1457% | 99.7686% | 214,819 | 884 / 5,120 | 3,808,928 | 21,263 |
| LogState Online | 96.1707% | 99.7988% | 186,739 | 896 / 3,904 | 3,784,160 | 21,164 |

| Policy | Peak sampled State (GiB/rank) | Final Log (GiB/rank) | Final Checkpoint (GiB/rank) |
|---|---:|---:|---:|
| MARCONI | 19.09 | 0.00 | 18.10 |
| LogState Default | 56.26 | 2.95 | 10.03 |
| LogState Online | 56.27 | 3.46 | 9.90 |
