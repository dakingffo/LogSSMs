#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo"
model=${1:?Usage: run_serving.sh MODEL_PATH [PORT]}
port=${2:-28300}
url="http://127.0.0.1:$port"
python=${PYTHON:-python}
export PYTHONPATH="$repo:$repo/python${PYTHONPATH:+:$PYTHONPATH}"

if curl -fsS --max-time 1 "$url/v1/models" >/dev/null 2>&1; then
    printf 'Port %s is already serving.\n' "$port" >&2
    exit 1
fi

root="$repo/experiment/microbenchmark/results"
mkdir -p "$root"
out=$(mktemp -d "$root/logstate-c64-$(date +%Y%m%d-%H%M%S).XXXXXXXX")
mkdir "$out/profiles"
printf 'Results directory %s\n' "$out"

LOGSSMS_PROFILE_SCHEDULER=1 LOGSSMS_PROFILE_MAX_BATCH_SAMPLES=32768 \
LOGSSMS_PROFILE_SCHEDULER_PATH="$out/profiles/scheduler.json" \
    "$python" -u -m logssms --model-path "$model" --tensor-parallel-size 2 \
    --cache-type logstate --granularity 16 --state-cache-dtype auto \
    --max-seq-len-override 18432 --max-running-requests 64 --cuda-graph-max-bs 64 \
    --max-prefill-tokens 8192 --memory-ratio 0.9 --scheduling-policy mixed \
    --mixed-prefill-tokens 128 --profile-flush-interval 0 --port "$port" >"$out/server.log" 2>&1 &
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

"$python" -u -m experiment.multiturn_oassat --api logssms --base-url "$url" \
    --tokenizer "$model" --dataset oasst2 --language en --num-trees 64 --warmup-trees 4 \
    --seed 0 --output-len 1024 --max-seq-len 18432 --engine LogState \
    --out-dir "$out" --name logstate-c64 2>&1 | tee "$out/client.log"

stop_server
trap - EXIT INT TERM
run="$out/logstate-c64"
for rank in 0 1; do
    if [[ ! -s "$out/profiles/scheduler.rank$rank.json" ]]; then
        printf 'Missing final scheduler profile for rank %s. See %s/server.log\n' "$rank" "$out" >&2
        exit 1
    fi
done
mv "$out/profiles" "$run/profiles"
"$python" -m experiment.microbenchmark.extract_main_exp_overhead \
    --run-dir "$run" --out-dir "$out" | tee "$out/extract.log"
