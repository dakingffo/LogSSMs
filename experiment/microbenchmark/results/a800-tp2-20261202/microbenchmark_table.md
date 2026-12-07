| Context | Prefill P50 (ms) | Prefill P99 (ms) | ParallelConstructionKernel P50 (ms) | ParallelConstructionKernel P99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1K | 156.98 | 160.81 | 5.47 | 5.49 |
| 2K | 277.4 | 278.35 | 8.73 | 8.84 |
| 4K | 547.48 | 550.16 | 17.23 | 17.31 |
| 8K | 1100.94 | 1105.32 | 34.41 | 34.51 |

### Serving run with concurrency 64

95.5% of reusable history tokens hit, including 271,471 parent-generated tokens. Pure-phase GPU timings exclude 490 mixed batches recorded by the server.

| Stage | Unit | Samples | P50 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total forward | ms | 10534 | 27.57 | 30.59 | 32.59 |
| Prepare | ms | 10534 | 0.05 | 2.03 | 3 |
| Graph replay | ms | 10534 | 27.22 | 29.41 | 31.27 |
| Match request | µs | 614 | 461.77 | 633.87 | 933.22 |
| Allocate and evict | µs | 11038 | 1198.41 | 5884.5 | 8950.75 |
| Process output | µs | 11038 | 274.49 | 609.22 | 1373.19 |
