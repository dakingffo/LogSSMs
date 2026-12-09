# ShareGPT linear multi-turn benchmark

Run Falcon-H1-34B-Instruct on **2× RTX PRO 6000** with TP=2 and BF16 model
weights and recurrent states. Compare LogState, MARCONI, vLLM `align`, and
SGLang `extra_buffer` at **16, 32, 48, and 64 concurrent sessions**. Start a
fresh server for each point. All four systems use a context limit of **18,432**
tokens, a configured running-request limit of **64**, and a memory fraction of
**0.9**. FlashStates is N/A for Falcon-H1 in this experiment.

Run these commands from the server's repository root.

```bash
cd /root/LogSSMs
MODEL=/root/autodl-fs/models/Falcon-H1-34B-Instruct
PORT=28300
OUT=runs/sharegpt
export CUDA_VISIBLE_DEVICES=0,1
```

## Start one server

### LogSSMs and MARCONI

Use the same engine, **hybrid prefill CUDA graphs**, an **8,192-token prefill**
budget, and a **128-token mixed prefill** budget for both cache types. Set
`CACHE=marconi` for the MARCONI points.

```bash
CACHE=logstate
case "$CACHE" in
  logstate)
    CACHE_ARGS=(--granularity 16 --merge-adjustment true --hit-materialization true --eager-state false)
    ;;
  marconi)
    CACHE_ARGS=(--block-size 128 --marconi-bootstrap-multiplier 5)
    ;;
esac

LOGSSMS_PROFILE_SCHEDULER=0 PYTHONPATH=.:python python -m logssms \
  --model-path "$MODEL" --tensor-parallel-size 2 --dtype bfloat16 \
  --state-cache-dtype bfloat16 --max-seq-len-override 18432 \
  --memory-ratio 0.9 --max-running-requests 64 --max-prefill-tokens 8192 \
  --scheduling-policy mixed --mixed-prefill-tokens 128 \
  --prefill-graph-mode hybrid --cuda-graph-max-bs 64 \
  --cache-type "$CACHE" "${CACHE_ARGS[@]}" --port "$PORT"
```

### vLLM

```bash
python experiment/utils/launch_server/launch_vllm.py \
  --vllm-python /root/autodl-tmp/vllm-venv/bin/python \
  "$MODEL" --host 127.0.0.1 --port "$PORT" --tensor-parallel-size 2 \
  --dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 \
  --max-model-len 18432 --max-num-seqs 64 --gpu-memory-utilization 0.9 \
  --enable-chunked-prefill --max-num-batched-tokens 8192 \
  --mamba-cache-mode align --enable-prefix-caching --enable-prompt-tokens-details
```

### SGLang

Enable mixed chunk scheduling with an 8,192-token chunk budget and a
16,384-token prefill limit, matching OASST2. Capture breakable prefill CUDA
graphs up to 2,048 tokens. Larger batches use eager execution. For a mixed
batch, the graph limit counts both new prefill tokens and decode tokens.
Record the actual running-request limit and State pool size at startup.

Use the patched SGLang source tree at `/root/autodl-tmp/sglang-falcon-mixed`
based on commit `8005df61d3`. It includes two changes for this workload.

- **Falcon-H1 prefill CUDA graph replay.** The original build crashed in the
  first breakable prefill graph replay even with the 2,048-token graph cap.
  The patch executes the Falcon-H1 Mamba-2 block eagerly between captured
  segments and reads the current batch's metadata at replay time. The other
  prefill segments can replay as graphs and the decode graphs remain enabled.
  The graph-break patch completed the four ShareGPT points with mixed chunk
  disabled. [SGLang issue #42774](https://github.com/sgl-project/sglang/issues/42774)
- **Mamba checkpoint tracking in mixed batches.** The pinned scheduler
  dropped the prefill checkpoint destinations and tracking mask when it
  appended decode rows. The `extra_buffer` backport preserves the prefill
  tracking tensors and marks the decode rows as untracked. The backport passed
  CPU regression tests. Verify actual mixed batches and checkpoint reuse
  before interpreting the mixed-on results.
  [SGLang PR #45435](https://github.com/sgl-project/sglang/pull/45435)

```bash
python experiment/utils/launch_server/launch_sglang.py \
  --sglang-python /root/autodl-tmp/sglang-venv/bin/python \
  --sglang-root /root/autodl-tmp/sglang-falcon-mixed \
  --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" --tp-size 2 \
  --dtype bfloat16 --mamba-ssm-dtype bfloat16 \
  --context-length 18432 --max-running-requests 64 --mem-fraction-static 0.9 \
  --chunked-prefill-size 8192 --max-prefill-tokens 16384 --page-size 1 \
  --enable-mixed-chunk --cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 2048 \
  --mamba-radix-cache-strategy extra_buffer --mamba-track-interval 256 \
  --mamba-full-memory-ratio 0.9
```

## Run the client

Each point starts with **4 independent warmup sessions**, with up to **64 output
tokens per warmup turn**. The measured sessions retain their separate history
and generate up to **1,024 output tokens per turn**. Both phases stop at EOS or
their output limit. A session has at most one request in flight.

Use `API=logssms ENGINE=LogState`, `API=logssms ENGINE=MARCONI`,
`API=vllm ENGINE=vLLM`, or `API=sglang ENGINE=SGLang`. Set `C` to the measured
concurrency for the point. For the SGLang mixed-chunk rerun, use
`OUT=runs/sharegpt-sglang-mixed` so the archived runs remain available.

```bash
API=logssms ENGINE=LogState C=16
PYTHONPATH=.:python python -m experiment.multiturn.sharegpt \
  --api "$API" --engine "$ENGINE" --base-url "http://127.0.0.1:$PORT" \
  --tokenizer "$MODEL" --dataset sharegpt --min-turns 6 --num-sessions "$C" \
  --warmup-sessions 4 --seed 0 --output-len 1024 --max-seq-len 18432 \
  --request-timeout 600 --out-dir "$OUT" --name "${ENGINE,,}-c$C"
```

The client selects complete alternating user/assistant conversations with at
least six user turns. Session selection reserves the full output budget to
check the context limit. Use `--prepare-only` to save the measured and warmup
workloads in `manifest.json` without contacting a server.

Each continuation appends a newly tokenized user suffix to the previous request's
exact prompt and generated IDs. Before comparing performance, check the verified
continuations and observed cache hits, including hits into prior generations.
Use matching manifest hashes at a given concurrency. `history.json` records
measured and warmup requests in separate fields.

## Plot the results

See the [shared plotting instructions](../README.md) for the combined main
figure and the ShareGPT appendix. Each run's report retains TPOT and
client-observed ITL percentiles.
