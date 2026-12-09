# FreeInference agentic benchmark

Run Qwen3.5-4B with TP=2 on two RTX PRO 6000 GPUs at 8 and 16 concurrent
sessions. Compare LogState, FlashStates, and SGLang `extra_buffer`. Start
LogState with [mixed scheduling and a 128-token prefill budget](../../utils/launch_server/README.md#agentic-experiments).

```bash
PYTHONPATH=.:python python -m experiment.agentic.freeinference \
  --api logssms --base-url http://127.0.0.1:28300 --tokenizer "$MODEL" \
  --engine "$ENGINE" --concurrency "$CONCURRENCY"
```

Set `MODEL` to the model path used by the server and `ENGINE` to the system name.
Use `--api flashstates --engine FlashStates` or `--api sglang --engine SGLang`
for the baselines. The client defaults to two sessions per concurrency slot and
a 256K context limit. Use the same workload arguments for all engines at a
given concurrency.

See the [shared plotting instructions](../README.md) for the combined main
figure and throughput appendix.
