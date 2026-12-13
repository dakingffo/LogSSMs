# CPU cache replay

The replay runs the production scheduler and cache manager with recorded output
tokens and CPU cache metadata. Supported `--mode` policies are `default` and
`online` (LogState), and `marconi` (Marconi hybrid block cache with optional
`--block-size` and `--bootstrap-multiplier`). Choose a trace mode independently
of the eviction policy.

| Trace mode | Input | Request release |
| --- | --- | --- |
| `eager` (default) | OASST2 history JSON | One outstanding request per session tree. Submit the next eligible request when its parent response is visible. |
| `dependencies` | Agent trace JSONL or history JSON | Release roots when a session opens and release children on the parent's final reply. Independent requests in the same session can overlap. |
| `trace_overlap` | Trace with request start times and API durations | Wait for the parent and all same-session requests whose recorded completion precedes or coincides with this request's arrival. Requests with overlapping intervals can run concurrently. |

`--tree-concurrency` limits open client sessions. The server's
`max_running_requests` controls admission independently. In the dependency-based modes,
each poll delivers all ready requests in trace order. The report records arrival
and admission iterations. `--batch-size` controls delivery in eager mode.

The dataset parser in `datasets/parser.py` reads Agent JSONL and normalizes it
to replay records. Session-local 64-token block hashes are mapped to
deterministic token IDs. A later prompt on the same stream supplies any
recoverable earlier output IDs. Output lengths follow the trace with EOS ignored.
Prompt continuity is exact for the reconstructed token IDs. The source trace
only exposes block-level relationships. Source timestamps determine dependency
inference and order among ready requests. In `trace_overlap` mode they also
determine which requests may overlap. Scheduler iterations have no fixed duration.

```bash
PYTHONPATH=python:. python -m experiment.utils.cpu_replay.replay \
  --mode default --trace-mode trace_overlap \
  --history datasets/cc-traces-weka-062126/traces.jsonl \
  --case /path/to/agent-case.json --trace-sessions 1 --tree-concurrency 1 \
  --skip-layout-snapshots --out /tmp/agent-replay.json
```

Set the case's context limit and cache capacity to fit the selected sessions.
`--trace-sessions` selects the first N rows. Without it, all sessions are read.

The [FreeInference memory sweep](../../ablation_memory_sweep/README.md) uses
the same `ReplayClient` for a separate FlashStates driver. Its
`--mode flashstates` option belongs to the sweep command and targets
Qwen3.5-4B TP=2. The driver runs the pinned FlashStates cache code on CPU.
