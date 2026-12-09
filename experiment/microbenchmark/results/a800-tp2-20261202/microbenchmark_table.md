| Context | Prefill P50 (ms) | Prefill P99 (ms) | ParallelConstructionKernel P50 (ms) | ParallelConstructionKernel P99 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 1K | 165.53 | 165.91 | 4.68 | 4.71 |
| 2K | 292.22 | 292.55 | 8.77 | 8.86 |
| 4K | 578.42 | 581.07 | 17.27 | 17.3 |
| 8K | 1164.6 | 1170.85 | 34.56 | 34.7 |

### Serving run with concurrency 64

96.4% of reusable history tokens hit, including 273,606 parent-generated tokens. Pure-phase GPU timings exclude 520 mixed batches recorded by the server.

| Stage | Unit | Samples | P50 | P95 | P99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total forward | ms | 10776 | 28.23 | 30.39 | 31.92 |
| Prepare | ms | 10776 | 0.05 | 0.05 | 0.05 |
| Graph replay | ms | 10776 | 28.09 | 30.23 | 31.74 |
| Match request | µs | 614 | 147.54 | 181.15 | 219.22 |
| Allocate and evict | µs | 11303 | 324.68 | 1661.07 | 2609.77 |
| Process output | µs | 11303 | 78.14 | 228.7 | 468.88 |
