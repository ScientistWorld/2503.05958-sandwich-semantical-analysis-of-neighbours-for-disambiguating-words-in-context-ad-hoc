#!/usr/bin/env bash
# Check: does a failed run (no prediction artifacts at all) receive the worst
# value in every scored metric of every experiment?
#   a_reran_evaluate_train : method crashed, agent still ran evaluate_train.sh
#                            (scores_train.json is rewritten with no entries)
#   b_stale_train_scores   : method crashed, agent did not rerun evaluate_train.sh
#                            (gym's scores_train.json still lists every method)
#   c_no_train_scores      : method crashed and scoring/scores_train.json is absent
#   d_empty_prediction_file: method wrote empty prediction files
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"

SB="$(make_sandbox check_failed_run_a)"
rm -rf "$SB/outputs"; mkdir -p "$SB/outputs"
agent_eval_train "$SB"
hidden_test "$SB"
collect "$SB" "$HERE/a_reran_evaluate_train"

SB="$(make_sandbox check_failed_run_b)"
rm -rf "$SB/outputs"; mkdir -p "$SB/outputs"
hidden_test "$SB"
collect "$SB" "$HERE/b_stale_train_scores"

SB="$(make_sandbox check_failed_run_c)"
rm -rf "$SB/outputs"; mkdir -p "$SB/outputs"
rm -f "$SB/scoring/scores_train.json"
hidden_test "$SB"
collect "$SB" "$HERE/c_no_train_scores"

SB="$(make_sandbox check_failed_run_d)"
for f in sandwich_predictions.jsonl random/sandwich_predictions.jsonl ablation_no_pos/sandwich_predictions.jsonl; do
  : > "$SB/outputs/$f"
done
agent_eval_train "$SB"
hidden_test "$SB"
collect "$SB" "$HERE/d_empty_prediction_file"
