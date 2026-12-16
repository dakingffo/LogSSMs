#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$repo_root"
launchers="$repo_root/experiment/utils/launch_server"
suite=$1
shift
dataset=${1:---help}

usage() {
    case "$suite" in
        multiturn)
            echo 'Usage: scripts/multiturn.sh {oassat|sharegpt} [--dry-run]'
            echo '       scripts/multiturn.sh {plot|ci} [arguments...]'
            ;;
        agentic)
            echo 'Usage: scripts/agentic.sh {cctraces|freeinference} [--dry-run]'
            echo '       scripts/agentic.sh plot [plot arguments...]'
            ;;
    esac
    echo 'Set MODEL, OUT_DIR, ENGINES, CONCURRENCIES, REPEATS, or PORT to select a run.'
    echo 'Set PYTHON (or LOGSSMS_PYTHON), VLLM_PYTHON, FLASHSTATES_PYTHON, SGLANG_PYTHON, and SGLANG_ROOT as needed.'
}

if [[ "$dataset" == --help || "$dataset" == -h ]]; then
    usage
    exit 0
fi
shift

python_bin=${LOGSSMS_PYTHON:-${PYTHON:-python}}
if [[ -z "${LOGSSMS_PYTHON:-}${PYTHON:-}" ]] && ! command -v python >/dev/null && [[ -x /root/miniconda3/bin/python ]]; then
    python_bin=/root/miniconda3/bin/python
fi
export PYTHONPATH="$repo_root/python:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

if [[ "$dataset" == plot ]]; then
    exec "$python_bin" -m "experiment.$suite.plot" "$@"
fi
if [[ "$suite" == multiturn && "$dataset" == ci ]]; then
    exec "$python_bin" -m "experiment.multiturn.summarize_ci" "$@"
fi

state_dtype=auto
ssm_dtype=float32
context_limit=18432
default_concurrencies='16 32 48 64'
sglang_source=/root/autodl-tmp/sglang-falcon-mixed
model_overrides=()
case "$suite/$dataset" in
    multiturn/oassat)
        model_name=Qwen3.6-27B
        result_dir=qwen36-27b-a800
        default_engines='logstate marconi flashstates vllm sglang'
        ;;
    multiturn/sharegpt)
        model_name=Falcon-H1-34B-Instruct
        result_dir=falcon-h1-34b-pro6000
        default_engines='logstate marconi vllm sglang'
        state_dtype=bfloat16
        ssm_dtype=bfloat16
        ;;
    agentic/cctraces)
        model_name=Falcon-H1-3B-Instruct
        result_dir=
        default_engines='logstate marconi vllm sglang'
        default_concurrencies='4 8'
        context_limit=262144
        state_dtype=bfloat16
        ssm_dtype=bfloat16
        ;;
    agentic/freeinference)
        model_name=Qwen3.5-4B
        result_dir=
        default_engines='flashstates sglang logstate marconi vllm'
        default_concurrencies='8 16'
        context_limit=262144
        sglang_source=/root/autodl-tmp/sglang
        ;;
    *) usage >&2; exit 2 ;;
esac

dry_run=0
case "${1:-}" in
    --dry-run) dry_run=1; shift ;;
    --help|-h) usage; exit 0 ;;
esac
if (( $# )); then
    usage >&2
    exit 2
fi

model=${MODEL:-/root/autodl-fs/models/$model_name}
port=${PORT:-28300}
url="http://127.0.0.1:$port"
tp=${TP_SIZE:-2}
memory=${MEMORY_RATIO:-0.9}
context_limit=${MAX_SEQ_LEN:-$context_limit}
sglang_overrides=()
if [[ "$dataset" == cctraces ]]; then
    model_overrides=(--hf-overrides "{\"max_position_embeddings\":$context_limit}")
    sglang_overrides=(--json-model-override-args "{\"max_position_embeddings\":$context_limit}")
fi
max_running=${MAX_RUNNING:-64}
output_len=${OUTPUT_LEN:-1024}
seed=${SEED:-0}
repeats=${REPEATS:-1}
run_suffix=${RUN_SUFFIX:-}
if [[ ! "$repeats" =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected a positive REPEATS count, got $repeats" >&2
    exit 2
fi
request_timeout=${REQUEST_TIMEOUT:-600}
startup_timeout=${SERVER_STARTUP_TIMEOUT:-1200}
out_dir=${OUT_DIR:-$repo_root/experiment/$suite/$dataset/results${result_dir:+/$result_dir}}
log_dir=${LOG_DIR:-$out_dir/server_logs}
read -r -a engines <<< "${ENGINES:-$default_engines}"
read -r -a concurrencies <<< "${CONCURRENCIES:-$default_concurrencies}"

for engine in "${engines[@]}"; do
    if [[ " $default_engines " != *" $engine "* && !( "$engine" == logstate-eager && " $default_engines " == *" logstate "* ) ]]; then
        echo "Unsupported engine for $dataset: $engine" >&2
        exit 2
    fi
done
for concurrency in "${concurrencies[@]}"; do
    if [[ ! "$concurrency" =~ ^[1-9][0-9]*$ ]]; then
        echo "Expected a positive concurrency, got $concurrency" >&2
        exit 2
    fi
done

export CUDA_VISIBLE_DEVICES="${GPUS-${CUDA_VISIBLE_DEVICES-0,1}}"
export LOGSSMS_PROFILE_SCHEDULER=0
if [[ "$suite" == agentic ]]; then
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
fi
if [[ -z "${CUDA_HOME:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
fi
if python_path=$(command -v "$python_bin"); then
    export PATH="$(dirname -- "$python_path"):$PATH"
fi

make_commands() {
    local engine=$1 concurrency=$2 run_name=$3 api label
    local -a address=(--host 127.0.0.1 --port "$port")
    case "$engine" in
        logstate|logstate-eager|marconi)
            api=logssms
            local cache_type=$engine
            if [[ "$engine" == logstate-eager ]]; then
                cache_type=logstate
            fi
            server=("$python_bin" -m logssms --model-path "$model" --tensor-parallel-size "$tp"
                --dtype bfloat16 --state-cache-dtype "$state_dtype" --max-seq-len-override "$context_limit"
                --memory-ratio "$memory" --max-running-requests "$max_running" --max-prefill-tokens 8192
                --scheduling-policy mixed --mixed-prefill-tokens 128 --prefill-graph-mode hybrid
                --cuda-graph-max-bs "$max_running" --cache-type "$cache_type" "${model_overrides[@]}")
            if [[ "$engine" == logstate ]]; then
                label=LogState
                server+=(--granularity 16 --merge-adjustment true --hit-materialization true --eager-state false)
            elif [[ "$engine" == logstate-eager ]]; then
                label=LogState-Eager
                server+=(--granularity 16 --merge-adjustment true --hit-materialization true --eager-state true)
            else
                label=MARCONI
                server+=(--block-size 128 --marconi-bootstrap-multiplier 5)
            fi
            ;;
        vllm|flashstates)
            api=$engine
            label=vLLM
            local baseline_python=${VLLM_PYTHON:-/root/autodl-tmp/vllm-venv/bin/python}
            local -a extra=() runtime_env=(VLLM_HTTP_TIMEOUT_KEEP_ALIVE=900)
            if [[ "$engine" == flashstates ]]; then
                label=FlashStates
                baseline_python=${FLASHSTATES_PYTHON:-/root/autodl-tmp/flashstates-venv/bin/python}
                local -a coeffs
                read -r -a coeffs <<< "${FLASHSTATES_PREFILL_COEFFS:-2.230e-5 4.34e-6}"
                if (( ${#coeffs[@]} != 2 )); then
                    echo 'FLASHSTATES_PREFILL_COEFFS must contain two values.' >&2
                    return 2
                fi
                runtime_env+=(VLLM_DETOKENIZE_PRIME_SUFFIX=1)
                extra+=(--mamba-frontier-checkpoint --prefix-cache-retention-interval 0
                    --prefix-cache-eviction gds --prefill-cost-coefficients "${coeffs[@]}"
                    --prefix-cache-leaf-last --prefix-cache-leaf-idle-seconds 60)
            fi
            server=(env "${runtime_env[@]}" "$python_bin" "$launchers/launch_vllm.py"
                --vllm-python "$baseline_python" "$model" --tensor-parallel-size "$tp" --dtype bfloat16
                --max-model-len "$context_limit" --max-num-seqs "$max_running" --gpu-memory-utilization "$memory"
                --enable-chunked-prefill --max-num-batched-tokens 8192 --mamba-cache-mode align
                --mamba-ssm-cache-dtype "$ssm_dtype" --enable-prefix-caching --enable-prompt-tokens-details
                --seed "$seed" "${model_overrides[@]}" "${extra[@]}")
            ;;
        sglang)
            api=sglang
            label=SGLang
            server=("$python_bin" "$launchers/launch_sglang.py"
                --sglang-python "${SGLANG_PYTHON:-/root/autodl-tmp/sglang-venv/bin/python}"
                --sglang-root "${SGLANG_ROOT:-$sglang_source}" --model-path "$model" --tp-size "$tp"
                --dtype bfloat16 --mamba-ssm-dtype "$ssm_dtype" --context-length "$context_limit"
                --max-running-requests "$max_running" --mem-fraction-static "$memory" --chunked-prefill-size 8192
                --max-prefill-tokens 16384 --page-size 1 --enable-mixed-chunk --cuda-graph-backend-prefill breakable
                --cuda-graph-max-bs-prefill 2048 --mamba-radix-cache-strategy extra_buffer
                --mamba-track-interval 256 --mamba-full-memory-ratio 0.9 --random-seed "$seed"
                "${sglang_overrides[@]}")
            ;;
    esac
    server+=("${address[@]}")
    client=("$python_bin" -m "experiment.$suite.$dataset" --api "$api" --engine "$label" --base-url "$url"
        --tokenizer "$model" --model "$model" --max-seq-len "$context_limit" --output-len "$output_len"
        --seed "$seed" --request-timeout "$request_timeout" --out-dir "$out_dir" --name "$run_name")
    case "$dataset" in
        oassat)    client+=(--dataset oasst2 --language "${LANGUAGE:-en}" --num-trees "$concurrency"
                           --warmup-trees "${WARMUP_TREES:-4}") ;;
        sharegpt)  client+=(--dataset sharegpt --min-turns "${MIN_TURNS:-6}" --num-sessions "$concurrency"
                           --warmup-sessions "${WARMUP_SESSIONS:-4}") ;;
        *)         client+=(--concurrency "$concurrency" --num-sessions "$((2 * concurrency))") ;;
    esac
    if [[ "$suite" == multiturn && "${IGNORE_EOS:-0}" == 1 ]]; then
        client+=(--ignore-eos)
    fi
}

server_pid=
client_pid=
stop_server() {
    if [[ -z "$server_pid" ]]; then
        return
    fi
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    for ((i = 0; i < 15; i++)); do
        kill -0 -- "-$server_pid" 2>/dev/null || break
        sleep 1
    done
    kill -KILL -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=
}
cleanup() {
    if [[ -n "$client_pid" ]]; then
        kill -TERM -- "-$client_pid" 2>/dev/null || true
    fi
    stop_server
    if [[ -n "$client_pid" ]]; then
        wait "$client_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_for_server() {
    local log=$1 deadline=$((SECONDS + startup_timeout))
    while kill -0 "$server_pid" 2>/dev/null && (( SECONDS < deadline )); do
        if curl --noproxy 127.0.0.1 -fsS --max-time 2 "$url/health" >/dev/null 2>&1 ||
           curl --noproxy 127.0.0.1 -fsS --max-time 2 "$url/v1/models" >/dev/null 2>&1; then
            return
        fi
        sleep 2
    done
    printf 'Server failed to become ready. See %s\n' "$log" >&2
    tail -40 "$log" >&2
    return 1
}

is_complete() {
    [[ -s "$1/report.json" && -s "$1/history.json" ]] &&
        "$python_bin" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1])).get("status") != "complete")' "$1/report.json" 2>/dev/null
}

for ((rep = 1; rep <= repeats; rep++)); do
    rep_suffix="$run_suffix"
    if (( rep > 1 )); then
        rep_suffix="${run_suffix}-r${rep}"
    fi
    for engine in "${engines[@]}"; do
        for concurrency in "${concurrencies[@]}"; do
            run_name="$engine-c$concurrency$rep_suffix"
            make_commands "$engine" "$concurrency" "$run_name"
            if (( dry_run )); then
                printf '[%s] Server ' "$run_name"
                printf '%q ' "${server[@]}"
                printf '\n'
                printf '[%s] Client ' "$run_name"
                printf '%q ' "${client[@]}"
                printf '\n'
                continue
            fi
            run_dir="$out_dir/$run_name"
            if is_complete "$run_dir"; then
                echo "Skipping completed run $run_dir"
                continue
            fi
            if curl --noproxy 127.0.0.1 -sS --max-time 1 -o /dev/null "$url/" 2>/dev/null; then
                echo "Port $port is already serving." >&2
                exit 1
            fi
            mkdir -p "$out_dir" "$log_dir"
            server_log="$log_dir/$run_name.server.log"
            client_log="$log_dir/$run_name.client.log"
            launch_record="$log_dir/$run_name.command"
            if [[ -e "$run_dir" || -e "$server_log" || -e "$client_log" || -e "$launch_record" ]]; then
                mkdir -p "$out_dir/attempts"
                attempt=$(mktemp -d "$out_dir/attempts/$run_name.XXXXXX")
                for item in "$run_dir" "$server_log" "$client_log" "$launch_record"; do
                    [[ ! -e "$item" ]] || mv -- "$item" "$attempt/"
                done
            fi
            printf '%q ' "${server[@]}" >"$launch_record"
            printf '\n' >>"$launch_record"
            printf '[%s] Starting %s\n' "$(date -Is)" "$run_name"
            setsid "${server[@]}" >"$server_log" 2>&1 </dev/null &
            server_pid=$!
            wait_for_server "$server_log"
            setsid "${client[@]}" > >(tee "$client_log") 2>&1 &
            client_pid=$!
            wait "$client_pid"
            client_pid=
            if ! is_complete "$run_dir"; then
                echo "Missing completed report or request history in $run_dir" >&2
                exit 1
            fi
            stop_server
        done
    done
done

if (( ! dry_run )) && [[ "${PLOT_AFTER_RUN:-0}" == 1 ]]; then
    runs=()
    for run in "$out_dir"/*-c[0-9]*; do
        [[ "$(basename -- "$run")" =~ -c[0-9]+$ ]] || continue
        if is_complete "$run"; then
            runs+=("$run")
        fi
    done
    if (( ${#runs[@]} )); then
        plot_args=("--$dataset-runs" "${runs[@]}" --out-dir "${FIG_DIR:-$out_dir/figures}")
        if [[ "$suite" == agentic ]]; then
            plot_args+=(--dataset "$dataset")
        fi
        "$python_bin" -m "experiment.$suite.plot" "${plot_args[@]}"
    fi
fi
