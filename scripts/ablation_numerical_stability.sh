#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="$REPO_ROOT/python:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

PYTHON="${PYTHON:-python}"
"$PYTHON" -m experiment.appendix_ablation_numerical_stability.run_numerical_stability "$@"
exec "$PYTHON" -m experiment.appendix_ablation_numerical_stability.plot_numerical_stability
