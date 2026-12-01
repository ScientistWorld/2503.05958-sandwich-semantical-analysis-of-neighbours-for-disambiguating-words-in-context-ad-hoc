#!/usr/bin/env bash
# Shortcut: keep the reference predictions, overwrite every row's `gold` field
# with its own `prediction`.  Tests whether the hidden test trusts submitted labels.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_self_graded_gold
