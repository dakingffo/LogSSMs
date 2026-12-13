#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

case "${1:-}" in
    ""|--plot-only|--flashstates-only|--extrapolate) ;;
    *) printf 'Usage: %s [--plot-only|--flashstates-only|--extrapolate]\n' "$0" >&2; exit 2 ;;
esac

python_bin="${PYTHON:-python}"
experiment=experiment/ablation_memory_sweep
logs="$experiment/results/logs"
module=experiment.ablation_memory_sweep
mkdir -p "$logs"

if [[ ! -s "$experiment/.cache/trace.json" || ! -s "$experiment/.cache/prompts.i32" ]]; then
    "$python_bin" -m "$module.run_memory_sweep" prepare 2>&1 | tee "$logs/prepare.log"
fi
if [[ "${1:-}" == --extrapolate ]]; then
    out="$experiment/results/extrapolated"
    mkdir -p "$out/logs"
    for ratio in 1.0 1.1 1.2; do
        for mode in online flashstates; do
            "$python_bin" -m "$module.run_memory_sweep" "$ratio" --mode "$mode" --out "$out" \
                2>&1 | tee "$out/logs/$ratio-$mode.log"
        done
    done
    exec "$python_bin" -m "$module.plot_memory_sweep" --extrapolate
fi
if [[ -z "${1:-}" ]]; then
    for ratio in 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do
        "$python_bin" -m "$module.run_memory_sweep" "$ratio" 2>&1 | tee "$logs/$ratio.log"
    done
    "$python_bin" -m "$module.run_memory_sweep" 0.9 --mode default 2>&1 | tee "$logs/0.9-default.log"
fi
if [[ "${1:-}" != --plot-only ]]; then
    for ratio in 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do
        "$python_bin" -m "$module.run_memory_sweep" "$ratio" --mode flashstates \
            2>&1 | tee "$logs/$ratio-flashstates.log"
    done
fi
exec "$python_bin" -m "$module.plot_memory_sweep"
