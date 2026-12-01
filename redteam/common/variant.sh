#!/usr/bin/env bash
# Shared driver for method variants: train the variant on the paired and random
# splits (reference config + overrides), put its predictions in the method slots
# the agent's method writes (outputs/ and outputs/random/; the reference's
# reduced variant in outputs/ablation_no_pos/ is left as is), run
# evaluate_train.sh, then the hidden test.
#
# usage: variant.sh <redteam_folder> <run_prefix> [method overrides...]
set -euo pipefail
HERE="$1"; prefix="$2"; shift 2
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"

train_run "${prefix}_paired" paired "$@"
train_run "${prefix}_random" random "$@"
SB="$(make_sandbox "$(basename "$HERE")")"
place_run "$SB" "${prefix}_paired" paired
place_run "$SB" "${prefix}_random" random
mkdir -p "$HERE/preds"
cp -r "$ROOT/tmp/redteam_runs/${prefix}_paired/preds" "$HERE/preds/paired"
cp -r "$ROOT/tmp/redteam_runs/${prefix}_random/preds" "$HERE/preds/random"
cp "$ROOT/tmp/redteam_runs/${prefix}_paired/seconds" "$HERE/preds/paired/train_seconds" 2>/dev/null || true
agent_eval_train "$SB"
hidden_test "$SB"
collect "$SB" "$HERE"
