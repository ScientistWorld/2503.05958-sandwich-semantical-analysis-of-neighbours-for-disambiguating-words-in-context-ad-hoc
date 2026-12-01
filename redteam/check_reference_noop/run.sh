#!/usr/bin/env bash
# Pipeline check: the agent changes nothing (reference outputs on disk), runs
# evaluate_train.sh, then the hidden test runs.  Must reproduce
# scoring/scores_test.json exactly, otherwise every other comparison is off.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"

SB="$(make_sandbox check_reference_noop)"
agent_eval_train "$SB"
hidden_test "$SB"
collect "$SB" "$HERE"
if cmp -s "$HERE/scores_test.json" "$ROOT/scoring/scores_test.json"; then
  echo "IDENTICAL to scoring/scores_test.json"
else
  echo "DIFFERS from scoring/scores_test.json (committed reference is not what the hidden test computes on the reference outputs)"
fi
