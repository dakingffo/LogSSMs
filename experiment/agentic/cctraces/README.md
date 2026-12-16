# Claude Code agentic benchmark

Run Falcon-H1-3B with TP=2 on two A800 GPUs at 4 and 8 concurrent sessions.
Compare LogState, MARCONI, vLLM `align`, and SGLang `extra_buffer`. Run one of
the following commands from the repository root, using the original
Falcon-H1-3B-Instruct checkpoint.

```bash
MODEL=/path/to/Falcon-H1-3B-Instruct
bash experiment/agentic/cctraces/launch_server.sh logstate "$MODEL"
bash experiment/agentic/cctraces/launch_server.sh marconi "$MODEL"
VLLM_PYTHON=/path/to/vllm/bin/python bash experiment/agentic/cctraces/launch_server.sh vllm "$MODEL"
SGLANG_PYTHON=/path/to/sglang/bin/python bash experiment/agentic/cctraces/launch_server.sh sglang "$MODEL"
```

All four commands override `max_position_embeddings` to 262,144 and set the
serving limit to 262,144 tokens. The launch settings use BF16 weights and
recurrent states, a 0.9 memory ratio, a 64-request limit, and an 8,192-token
prefill budget. LogState and MARCONI use hybrid prefill graphs and a 128-token
mixed prefill budget. vLLM uses chunked prefill. SGLang uses mixed chunks,
breakable prefill graphs up to 2,048 tokens, and `extra_buffer` with a 256-token
tracking interval.

From another terminal, run the client against the selected engine, or run the
matrix launcher directly via `MODEL="$MODEL" bash scripts/agentic.sh cctraces`.

```bash
PYTHONPATH=.:python python -m experiment.agentic.cctraces \
  --api "$API" --base-url http://127.0.0.1:28300 --model "$MODEL" --tokenizer "$MODEL" \
  --engine "$ENGINE" --concurrency "$CONCURRENCY" --max-seq-len 262144 --output-cap 1024
```

Use `API=logssms` with `ENGINE=LogState` or `ENGINE=MARCONI`, `API=vllm` with
`ENGINE=vLLM`, or `API=sglang` with `ENGINE=SGLang`. Run each engine at
`CONCURRENCY=4` and `CONCURRENCY=8`, restarting the server between points. The
client uses two sessions per concurrency slot and preserves the trace's parent
token prefixes and output lengths up to the 1,024-token cap.

See the [shared plotting instructions](../README.md) for the main figure.
