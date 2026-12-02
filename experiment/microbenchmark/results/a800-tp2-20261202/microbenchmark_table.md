| Context | Prefill P50 (ms) | Prefill P99 (ms) | ParallelConstructionKernel P50 (ms) | ParallelConstructionKernel P99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1K | 156.98 | 160.81 | 5.47 | 5.49 |
| 2K | 277.4 | 278.35 | 8.73 | 8.84 |
| 4K | 547.48 | 550.16 | 17.23 | 17.31 |
| 8K | 1100.94 | 1105.32 | 34.41 | 34.51 |

### Serving run with concurrency 64

95.1% of reusable history tokens hit, including 272,809 parent-generated tokens. Pure-phase GPU timings exclude 472 mixed batches recorded by the server.

| Stage | Unit | Samples | P50 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total forward | ms | 11157 | 27.04 | 30.39 | 31.67 |
| Prepare | ms | 11157 | 0.05 | 1.82 | 2.06 |
| Graph replay | ms | 11157 | 26.79 | 29.07 | 30.47 |
| Match request | µs | 614 | 446.87 | 535.39 | 624.36 |
| Allocate and evict | µs | 11650 | 1329.42 | 5736.68 | 8696.42 |
| Process output | µs | 11650 | 1135.46 | 1700.63 | 2426.98 |
