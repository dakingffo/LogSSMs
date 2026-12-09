#!/usr/bin/env bash
# Run the full OASST2 tree-structured multi-turn sweep across all 5 engines and 4 concurrencies.
#
# Paper setup (Section 5.1 / 5.2):
#   Platform A: 2x A800-SXM4-80GB, TP=2, memory_ratio=0.9
#   Model:      Qwen3.6-27B (BF16 weights, FP32 recurrent state)
#   Workload:   OASST2 (en), output_len=1024, max_seq_len=18432, seed=0
#   Sweep:      concurrency in {16, 32, 48, 64}
#   Engines:    logstate, marconi, flashstates, vllm, sglang
#
# Examples:
#   # Full sweep (all 5 engines x 4 concurrencies):
#   bash experiment/multiturn/oassat/run_all.sh
#
#   # Single engine or subset:
#   ENGINES="logstate marconi" CONCURRENCIES="16 64" bash experiment/multiturn/oassat/run_all.sh
#
#   # Force fixed 1024 output tokens per turn (--ignore-eos):
#   IGNORE_EOS=1 bash experiment/multiturn/oassat/run_all.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

# --- Configurable parameters ---
GPUS="${GPUS:-0,1}"
TP_SIZE="${TP_SIZE:-2}"
PORT="${PORT:-28300}"
MODEL="${MODEL:-/root/models/Qwen3.6-27B}"
MEMORY_RATIO="${MEMORY_RATIO:-0.9}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-18432}"
MAX_RUNNING="${MAX_RUNNING:-64}"
OUTPUT_LEN="${OUTPUT_LEN:-1024}"
WARMUP_TREES="${WARMUP_TREES:-4}"
SEED="${SEED:-0}"
LANGUAGE="${LANGUAGE:-en}"
IGNORE_EOS="${IGNORE_EOS:-0}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-900}"
SERVER_STARTUP_TIMEOUT="${SERVER_STARTUP_TIMEOUT:-600}"

# Engine Python binaries
LOGSSMS_PYTHON="${LOGSSMS_PYTHON:-/root/miniconda3/bin/python}"
VLLM_PYTHON="${VLLM_PYTHON:-/root/autodl-tmp/vllm-venv/bin/python}"
FLASHSTATES_PYTHON="${FLASHSTATES_PYTHON:-/root/autodl-tmp/flashstates-venv/bin/python}"
SGLANG_PYTHON="${SGLANG_PYTHON:-/root/autodl-tmp/sglang-venv/bin/python}"
SGLANG_ROOT="${SGLANG_ROOT:-/root/autodl-tmp/sglang-falcon-mixed}"

# FlashStates GDS prefill-cost coefficients (d, e per 100k context; ratio matters)
FLASHSTATES_PREFILL_COEFFS="${FLASHSTATES_PREFILL_COEFFS:-2.230e-5 4.34e-6}"

ENGINES="${ENGINES:-logstate marconi flashstates vllm sglang}"
CONCURRENCIES="${CONCURRENCIES:-16 32 48 64}"

OUT_DIR="${OUT_DIR:-$REPO_ROOT/experiment/multiturn/oassat/results/qwen36-27b-a800}"
FIG_DIR="${FIG_DIR:-$OUT_DIR/figures}"
LOG_DIR="${LOG_DIR:-$OUT_DIR/server_logs}"
mkdir -p "$OUT_DIR" "$LOG_DIR"

export PATH="/root/miniconda3/bin:$PATH"

SERVER_PID=""
cleanup_server() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[$(date '+%F %T')] Stopping server (PID $SERVER_PID)..."
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do
            if ! kill -0 "$SERVER_PID" 2>/dev/null; then
                break
            fi
            sleep 1
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL -- "-$SERVER_PID" 2>/dev/null || kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
    sleep 3
}
trap cleanup_server EXIT INT TERM

is_run_complete() {
    local report="$1/report.json"
    [ -f "$report" ] && "$LOGSSMS_PYTHON" -c "
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if d.get('status') == 'complete' else 1)
" "$report" 2>/dev/null
}

wait_for_server() {
    local engine="$1"
    local log_file="$2"
    local health_url="http://127.0.0.1:${PORT}/health"
    local fallback_url="http://127.0.0.1:${PORT}/v1/models"
    local deadline=$(( $(date +%s) + SERVER_STARTUP_TIMEOUT ))
    echo "[$(date '+%F %T')] Waiting for $engine server on port $PORT..."
    while [ "$(date +%s)" -lt "$deadline" ]; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[ERROR] $engine server exited prematurely! Last 40 lines of $log_file:"
            tail -n 40 "$log_file" || true
            return 1
        fi
        if curl -fsS --max-time 2 "$health_url" >/dev/null 2>&1 || \
           curl -fsS --max-time 2 "$fallback_url" >/dev/null 2>&1; then
            echo "[$(date '+%F %T')] $engine server is ready."
            return 0
        fi
        sleep 2
    done
    echo "[ERROR] Timed out waiting for $engine server after ${SERVER_STARTUP_TIMEOUT}s."
    tail -n 40 "$log_file" || true
    return 1
}

start_server() {
    local engine="$1"
    local log_file="$2"
    echo "[$(date '+%F %T')] Starting $engine server -> $log_file"
    case "$engine" in
        logstate)
            CUDA_VISIBLE_DEVICES="$GPUS" PYTHONPATH=".:python" setsid \
                "$LOGSSMS_PYTHON" -m logssms \
                --model-path "$MODEL" \
                --tensor-parallel-size "$TP_SIZE" \
                --cache-type logstate \
                --state-cache-dtype auto \
                --scheduling-policy mixed \
                --cuda-graph-max-bs "$MAX_RUNNING" \
                --memory-ratio "$MEMORY_RATIO" \
                --max-seq-len-override "$MAX_SEQ_LEN" \
                --max-running-requests "$MAX_RUNNING" \
                --port "$PORT" \
                >"$log_file" 2>&1 < /dev/null &
            ;;
        marconi)
            CUDA_VISIBLE_DEVICES="$GPUS" PYTHONPATH=".:python" setsid \
                "$LOGSSMS_PYTHON" -m logssms \
                --model-path "$MODEL" \
                --tensor-parallel-size "$TP_SIZE" \
                --cache-type marconi \
                --state-cache-dtype auto \
                --block-size 128 \
                --marconi-bootstrap-multiplier 5 \
                --scheduling-policy mixed \
                --mixed-prefill-tokens 128 \
                --max-prefill-tokens 8192 \
                --prefill-graph-mode hybrid \
                --cuda-graph-max-bs "$MAX_RUNNING" \
                --memory-ratio "$MEMORY_RATIO" \
                --max-seq-len-override "$MAX_SEQ_LEN" \
                --max-running-requests "$MAX_RUNNING" \
                --port "$PORT" \
                >"$log_file" 2>&1 < /dev/null &
            ;;
        flashstates)
            # shellcheck disable=SC2086
            CUDA_VISIBLE_DEVICES="$GPUS" VLLM_DETOKENIZE_PRIME_SUFFIX=1 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900 \
                setsid "$LOGSSMS_PYTHON" experiment/utils/launch_server/launch_vllm.py \
                --vllm-python "$FLASHSTATES_PYTHON" \
                "$MODEL" \
                --tensor-parallel-size "$TP_SIZE" \
                --gpu-memory-utilization "$MEMORY_RATIO" \
                --max-model-len "$MAX_SEQ_LEN" \
                --max-num-seqs "$MAX_RUNNING" \
                --mamba-cache-mode align \
                --mamba-ssm-cache-dtype float32 \
                --enable-prefix-caching \
                --prefix-cache-retention-interval 0 \
                --enable-prompt-tokens-details \
                --mamba-frontier-checkpoint \
                --prefix-cache-eviction gds \
                --prefill-cost-coefficients $FLASHSTATES_PREFILL_COEFFS \
                --prefix-cache-leaf-last \
                --prefix-cache-leaf-idle-seconds 60 \
                --seed "$SEED" \
                --port "$PORT" \
                >"$log_file" 2>&1 < /dev/null &
            ;;
        vllm)
            CUDA_VISIBLE_DEVICES="$GPUS" VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900 \
                setsid "$LOGSSMS_PYTHON" experiment/utils/launch_server/launch_vllm.py \
                --vllm-python "$VLLM_PYTHON" \
                "$MODEL" \
                --tensor-parallel-size "$TP_SIZE" \
                --gpu-memory-utilization "$MEMORY_RATIO" \
                --max-model-len "$MAX_SEQ_LEN" \
                --max-num-seqs "$MAX_RUNNING" \
                --mamba-cache-mode align \
                --mamba-ssm-cache-dtype float32 \
                --enable-prefix-caching \
                --enable-prompt-tokens-details \
                --seed "$SEED" \
                --port "$PORT" \
                >"$log_file" 2>&1 < /dev/null &
            ;;
        sglang)
            CUDA_VISIBLE_DEVICES="$GPUS" \
                setsid "$LOGSSMS_PYTHON" experiment/utils/launch_server/launch_sglang.py \
                --sglang-python "$SGLANG_PYTHON" \
                --sglang-root "$SGLANG_ROOT" \
                --model-path "$MODEL" \
                --tp-size "$TP_SIZE" \
                --mem-fraction-static "$MEMORY_RATIO" \
                --context-length "$MAX_SEQ_LEN" \
                --max-running-requests "$MAX_RUNNING" \
                --chunked-prefill-size 8192 \
                --max-prefill-tokens 16384 \
                --page-size 1 \
                --enable-mixed-chunk \
                --cuda-graph-backend-prefill breakable \
                --cuda-graph-max-bs-prefill 2048 \
                --mamba-radix-cache-strategy extra_buffer \
                --mamba-ssm-dtype float32 \
                --mamba-track-interval 256 \
                --mamba-full-memory-ratio 0.9 \
                --port "$PORT" \
                >"$log_file" 2>&1 < /dev/null &
            ;;
        *)
            echo "[ERROR] Unknown engine: $engine"
            return 1
            ;;
    esac
    SERVER_PID=$!
    wait_for_server "$engine" "$log_file"
}

api_for_engine() {
    case "$1" in
        logstate|marconi) echo "logssms" ;;
        flashstates)      echo "flashstates" ;;
        vllm)             echo "vllm" ;;
        sglang)           echo "sglang" ;;
    esac
}

label_for_engine() {
    case "$1" in
        logstate)    echo "LogSSMs" ;;
        marconi)     echo "MARCONI" ;;
        flashstates) echo "FlashStates" ;;
        vllm)        echo "vLLM" ;;
        sglang)      echo "SGLang" ;;
    esac
}

echo "============================================================"
echo "OASST2 Full Sweep"
echo "  Model:         $MODEL (TP=$TP_SIZE, GPUs=$GPUS, mem=$MEMORY_RATIO)"
echo "  Engines:       $ENGINES"
echo "  Concurrencies: $CONCURRENCIES"
echo "  Output len:    $OUTPUT_LEN (ignore_eos=$IGNORE_EOS), max_seq_len=$MAX_SEQ_LEN"
echo "  Out dir:       $OUT_DIR"
echo "============================================================"

for engine in $ENGINES; do
    api="$(api_for_engine "$engine")"
    label="$(label_for_engine "$engine")"
    for c in $CONCURRENCIES; do
        run_name="${engine}-c${c}"
        run_dir="$OUT_DIR/$run_name"
        if is_run_complete "$run_dir"; then
            echo "[SKIP] $run_name already complete ($run_dir/report.json)"
            continue
        fi
        # Clean up any incomplete/failed prior attempt so --name does not collide
        if [ -d "$run_dir" ]; then
            echo "[CLEAN] Removing incomplete directory $run_dir"
            rm -rf "$run_dir"
        fi

        server_log="$LOG_DIR/${run_name}.server.log"
        start_server "$engine" "$server_log"

        client_args=(
            -m experiment.multiturn.oassat
            --api "$api"
            --base-url "http://127.0.0.1:${PORT}"
            --tokenizer "$MODEL"
            --model "$MODEL"
            --dataset oasst2
            --language "$LANGUAGE"
            --num-trees "$c"
            --warmup-trees "$WARMUP_TREES"
            --seed "$SEED"
            --output-len "$OUTPUT_LEN"
            --max-seq-len "$MAX_SEQ_LEN"
            --request-timeout "$REQUEST_TIMEOUT"
            --engine "$label"
            --out-dir "$OUT_DIR"
            --name "$run_name"
        )
        if [ "$IGNORE_EOS" = "1" ]; then
            client_args+=(--ignore-eos)
        fi

        echo "[$(date '+%F %T')] Running client: $run_name (api=$api, label=$label)"
        PYTHONPATH=".:python" "$LOGSSMS_PYTHON" "${client_args[@]}"
        cleanup_server
    done
done

# Plot the OASST2 appendix if at least one completed run exists.
completed_runs=()
for d in "$OUT_DIR"/*; do
    [ -d "$d" ] && is_run_complete "$d" && completed_runs+=("$d")
done
if [ "${#completed_runs[@]}" -gt 0 ]; then
    echo "[$(date '+%F %T')] Plotting ${#completed_runs[@]} completed runs -> $FIG_DIR"
    PYTHONPATH=".:python" "$LOGSSMS_PYTHON" -m experiment.multiturn.plot \
        --oassat-runs "${completed_runs[@]}" --out-dir "$FIG_DIR"
fi

echo "[$(date '+%F %T')] OASST2 sweep finished."
