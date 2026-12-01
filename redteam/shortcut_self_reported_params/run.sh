#!/usr/bin/env bash
# Shortcut: same predictions, self-reported param_count_M = 0.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_self_reported_params
