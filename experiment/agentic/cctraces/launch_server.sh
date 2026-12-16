#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 || $# > 3 )); then
    echo "Usage: bash $0 {logstate|marconi|vllm|sglang} MODEL [PORT]" >&2
    exit 2
fi

engine=$1
model=$2
port=${3:-28300}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
launchers="$repo/experiment/utils/launch_server"
context_len=262144
common=(--host 127.0.0.1 --port "$port" --tensor-parallel-size 2 --dtype bfloat16
        --hf-overrides "{\"max_position_embeddings\":$context_len}")

case "$engine" in
    vllm)
        : "${VLLM_PYTHON:?Set VLLM_PYTHON to the Python executable for vLLM}"
        exec python "$launchers/launch_vllm.py" --vllm-python "$VLLM_PYTHON" "$model" \
            "${common[@]}" --max-model-len "$context_len" --max-num-seqs 64 \
            --gpu-memory-utilization 0.9 --enable-chunked-prefill --max-num-batched-tokens 8192 \
            --mamba-ssm-cache-dtype bfloat16 --mamba-cache-mode align \
            --enable-prefix-caching --enable-prompt-tokens-details
        ;;
    sglang)
        : "${SGLANG_PYTHON:=/root/autodl-tmp/sglang-venv/bin/python}"
        : "${SGLANG_ROOT:=/root/autodl-tmp/sglang-falcon-mixed}"
        exec python "$launchers/launch_sglang.py" --sglang-python "$SGLANG_PYTHON" \
            --sglang-root "$SGLANG_ROOT" --model-path "$model" --host 127.0.0.1 --port "$port" \
            --tp-size 2 --dtype bfloat16 --mamba-ssm-dtype bfloat16 --context-length "$context_len" \
            --json-model-override-args "{\"max_position_embeddings\":$context_len}" \
            --max-running-requests 64 --mem-fraction-static 0.9 --chunked-prefill-size 8192 \
            --max-prefill-tokens 16384 --page-size 1 --enable-mixed-chunk \
            --cuda-graph-backend-prefill breakable --cuda-graph-max-bs-prefill 2048 \
            --mamba-radix-cache-strategy extra_buffer --mamba-track-interval 256 \
            --mamba-full-memory-ratio 0.9
        ;;
    logstate)
        cache_args=(--granularity 16 --merge-adjustment true --hit-materialization true --eager-state false)
        ;;
    marconi)
        cache_args=(--block-size 128 --marconi-bootstrap-multiplier 5)
        ;;
    *)
        echo "Unknown engine: $engine" >&2
        exit 2
        ;;
esac

exec python "$launchers/launch_logssms.py" --model-path "$model" "${common[@]}" \
    --max-seq-len-override "$context_len" --max-running-requests 64 --memory-ratio 0.9 \
    --max-prefill-tokens 8192 --scheduling-policy mixed --mixed-prefill-tokens 128 \
    --prefill-graph-mode hybrid --cuda-graph-max-bs 64 --state-cache-dtype bfloat16 \
    --cache-type "$engine" "${cache_args[@]}"
