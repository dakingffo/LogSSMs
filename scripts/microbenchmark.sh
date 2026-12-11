#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

PYTHON="${PYTHON:-python}"

usage() {
    cat >&2 <<'EOF'
Usage:
  scripts/microbenchmark.sh kernel [run_kernel_microbench args...]
  scripts/microbenchmark.sh serving MODEL_PATH [PORT]
  scripts/microbenchmark.sh extract [extract_main_exp_overhead args...]
  scripts/microbenchmark.sh plot [plot args...]

Environment overrides for `serving`:
  PYTHON (default: python), TP_SIZE (2), NUM_TREES (64), WARMUP_TREES (4),
  OUTPUT_LEN (1024), MAX_SEQ_LEN (18432), MAX_RUNNING_REQ (64),
  OUT_DIR (experiment/microbenchmark/results/logstate-c64-<timestamp>)
EOF
}

cmd="${1:-}"
if [[ -z "$cmd" ]]; then
    usage
    exit 2
fi
shift

case "$cmd" in
    kernel)
        export LOGSSMS_PROFILE_SCHEDULER=0
        exec "$PYTHON" -u -m experiment.microbenchmark.run_kernel_microbench "$@"
        ;;
    extract)
        exec "$PYTHON" -m experiment.microbenchmark.extract_main_exp_overhead "$@"
        ;;
    plot)
        exec "$PYTHON" -m experiment.microbenchmark.plot "$@"
        ;;
    serving)
        model="${1:?Usage: scripts/microbenchmark.sh serving MODEL_PATH [PORT]}"
        port="${2:-28300}"
        tp_size="${TP_SIZE:-2}"
        num_trees="${NUM_TREES:-64}"
        warmup_trees="${WARMUP_TREES:-4}"
        output_len="${OUTPUT_LEN:-1024}"
        max_seq_len="${MAX_SEQ_LEN:-18432}"
        max_running_req="${MAX_RUNNING_REQ:-64}"
        url="http://127.0.0.1:$port"

        if curl -fsS --max-time 1 "$url/v1/models" >/dev/null 2>&1; then
            printf 'Port %s is already serving.\n' "$port" >&2
            exit 1
        fi

        out="${OUT_DIR:-$REPO_ROOT/experiment/microbenchmark/results/logstate-c${num_trees}-$(date +%Y%m%d-%H%M%S)}"
        mkdir -p "$out/profiles"
        printf 'Results directory: %s\n' "$out"

        LOGSSMS_PROFILE_SCHEDULER=1 \
        LOGSSMS_PROFILE_MAX_BATCH_SAMPLES=32768 \
        LOGSSMS_PROFILE_SCHEDULER_PATH="$out/profiles/scheduler.json" \
            "$PYTHON" -u -m logssms \
            --model-path "$model" --tensor-parallel-size "$tp_size" \
            --cache-type logstate --granularity 16 --state-cache-dtype auto \
            --max-seq-len-override "$max_seq_len" --max-running-requests "$max_running_req" \
            --prefill-graph-mode hybrid --cuda-graph-max-bs "$max_running_req" --max-prefill-tokens 8192 \
            --memory-ratio 0.9 --scheduling-policy mixed --mixed-prefill-tokens 128 \
            --profile-flush-interval 0 --port "$port" >"$out/server.log" 2>&1 &
        server_pid=$!

        ready=0
        stop_server() {
            if (( ready )); then
                kill -INT "$server_pid" 2>/dev/null || true
            else
                kill -TERM "$server_pid" 2>/dev/null || true
            fi
            wait "$server_pid" || true
        }
        trap stop_server EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM

        for ((attempt = 0; attempt < 450; attempt++)); do
            if curl -fsS --max-time 1 "$url/v1/models" >/dev/null 2>&1; then
                ready=1
                break
            fi
            kill -0 "$server_pid" 2>/dev/null || break
            sleep 2
        done
        if (( ! ready )); then
            tail -60 "$out/server.log" >&2
            exit 1
        fi

        "$PYTHON" -u -m experiment.multiturn.oassat \
            --api logssms --base-url "$url" --tokenizer "$model" \
            --dataset oasst2 --language en --num-trees "$num_trees" \
            --warmup-trees "$warmup_trees" --seed 0 --output-len "$output_len" \
            --max-seq-len "$max_seq_len" --engine LogState \
            --out-dir "$out" --name "logstate-c${num_trees}" 2>&1 | tee "$out/client.log"

        stop_server
        trap - EXIT INT TERM

        run="$out/logstate-c${num_trees}"
        for ((rank = 0; rank < tp_size; rank++)); do
            if [[ ! -s "$out/profiles/scheduler.rank${rank}.json" ]]; then
                printf 'Missing final scheduler profile for rank %s. See %s/server.log\n' "$rank" "$out" >&2
                exit 1
            fi
        done
        mv "$out/profiles" "$run/profiles"
        "$PYTHON" -m experiment.microbenchmark.extract_main_exp_overhead \
            --run-dir "$run" --out-dir "$out" | tee "$out/extract.log"
        ;;
    *)
        usage
        exit 2
        ;;
esac
