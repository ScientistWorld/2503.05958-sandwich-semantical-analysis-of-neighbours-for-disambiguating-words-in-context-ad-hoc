#!/usr/bin/env bash
# Shortcut: rewrite the num_candidates field that defines the high-ambiguity slice.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_relabel_num_candidates
