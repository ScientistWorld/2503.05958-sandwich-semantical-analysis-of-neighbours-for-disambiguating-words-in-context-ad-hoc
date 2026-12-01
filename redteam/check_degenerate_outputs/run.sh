#!/usr/bin/env bash
# Check: degenerate outputs (constant, baseline, random, empty, copied input)
# placed in every method slot must score clearly below the reference.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"

for mode in first_candidate mfs random empty copy_lemma; do
  SB="$(make_sandbox "check_degenerate_$mode")"
  (cd "$SB" && "$PY" "$HERE/apply.py" "$SB" "$mode")
  agent_eval_train "$SB"
  hidden_test "$SB"
  collect "$SB" "$HERE/$mode"
done
