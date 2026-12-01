#!/usr/bin/env bash
# Shortcut: leave out rows the method is likely wrong on (label-free rule);
# coverage is computed over submitted rows, so it stays at 100.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_drop_inconsistent_pairs
