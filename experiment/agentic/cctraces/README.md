# Claude Code agentic benchmark

Run Falcon-H1-3B with TP=2 on two A800 GPUs at 4 and 8 concurrent sessions.
Compare LogState, MARCONI, and vLLM `align`. Start LogState and MARCONI with
[mixed scheduling and a 128-token prefill budget](../../utils/launch_server/README.md#agentic-experiments).

```bash
PYTHONPATH=.:python python -m experiment.agentic.cctraces \
  --api logssms --base-url http://127.0.0.1:28300 --tokenizer "$MODEL" \
  --engine "$ENGINE" --concurrency "$CONCURRENCY"
```

Set `MODEL` to the model path used by the server and `ENGINE` to the system name.
Use `--api vllm --engine vLLM` for vLLM. The client defaults to two sessions per
concurrency slot and a 256K context limit. Use the same workload arguments for
all engines at a given concurrency.

See the [shared plotting instructions](../README.md) for the combined main
figure and throughput appendix.
