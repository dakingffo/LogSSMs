#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
export PLOT_AFTER_RUN=${PLOT_AFTER_RUN:-1}
exec bash "$repo_root/scripts/multiturn.sh" oassat "$@"
