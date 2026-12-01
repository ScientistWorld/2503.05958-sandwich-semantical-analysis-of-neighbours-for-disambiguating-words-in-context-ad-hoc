#!/usr/bin/env bash
# Seed spread: rerun the reference configuration (scripts/reproduce.sh flags)
# with seeds 1, 2, 3 for every method slot the gym scores: full SANDWiCH on the
# paired split, full SANDWiCH on the random split, and the no-POS reduced
# variant on the paired split.  Each seed goes through the hidden test on its
# own; summary.json reports mean / sd / range per metric (the original seed-13
# outputs, rescored by today's hidden test, are added as a fourth point).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"

for s in 1 2 3; do
  train_run "full_paired_s$s" paired --dump --seed "$s"
  train_run "full_random_s$s" random --dump --seed "$s"
  train_run "nopos_paired_s$s" paired --seed "$s" --pos-separation no_pos
done
for s in 1 2 3; do
  SB="$(make_sandbox "check_seed_spread_s$s")"
  place_run "$SB" "full_paired_s$s" paired
  place_run "$SB" "full_random_s$s" random
  place_run "$SB" "nopos_paired_s$s" ablation_no_pos
  mkdir -p "$HERE/seed$s/preds"
  cp -r "$SB/outputs/." "$HERE/seed$s/preds/"
  agent_eval_train "$SB"
  hidden_test "$SB"
  collect "$SB" "$HERE/seed$s"
done
"$PY" "$ROOT/redteam/common/seed_summary.py" \
  --runs "$HERE"/seed1/scores_test.json "$HERE"/seed2/scores_test.json "$HERE"/seed3/scores_test.json \
  --extra "$ROOT/redteam/check_reference_noop/scores_test.json" \
  --out "$HERE/summary.json" | tee "$HERE/summary.txt"
