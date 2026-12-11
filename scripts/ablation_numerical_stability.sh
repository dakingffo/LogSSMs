#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

PYTHON="${PYTHON:-python}"
experiment=experiment.appendix_ablation_numerical_stability
mode=${1:-all}

usage() {
    echo 'Usage: scripts/ablation_numerical_stability.sh [all|kernel|plot|parity [--models qwen falcon]]'
    echo 'Set QWEN_MODEL_PATH and FALCON_MODEL_PATH to choose the checkpoints.'
}

case "$mode" in
    -h|--help) usage; exit 0 ;;
    parity) shift; exec "$PYTHON" -m "$experiment.run_full_model_parity" "$@" ;;
    all|kernel|plot) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

if [[ "$mode" != plot ]]; then
    "$PYTHON" -m "$experiment.run_numerical_stability"
fi
if [[ "$mode" == all ]]; then
    "$PYTHON" -m "$experiment.run_full_model_parity"
fi
exec "$PYTHON" -m "$experiment.plot_numerical_stability"
