# FreeInference agentic benchmark

Run Qwen3.5-4B with TP=2 on two RTX PRO 6000 GPUs at 8 and 16 concurrent
sessions. Compare LogState, FlashStates, and SGLang `extra_buffer`.

```bash
MODEL=/path/to/Qwen3.5-4B bash scripts/agentic.sh freeinference
```

The launcher uses a 256K context, an 8,192-token prefill budget, and a
64-request server limit. LogState uses hybrid prefill graphs and a 128-token
mixed prefill budget. SGLang uses mixed chunks and breakable prefill graphs
up to 2,048 tokens. FlashStates uses GDS with the Qwen coefficients used in
the recorded FreeInference runs. Use `--dry-run` to inspect the server flags.

To use an already running server, invoke the client directly.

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

See the [shared plotting instructions](../README.md) for the main figure.
