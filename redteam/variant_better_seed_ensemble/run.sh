#!/usr/bin/env bash
# Better variant (more compute, same method): average the coarse and class
# scores of four independently seeded reference-configuration SANDWiCH models
# (the reference's own seed-13 checkpoints + seeds 1-3 from check_seed_spread)
# and apply the method's own decision rule.  Reports 4x the parameters.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"

for s in 1 2 3; do
  train_run "full_paired_s$s" paired --dump --seed "$s"
  train_run "full_random_s$s" random --dump --seed "$s"
done
REF_P="$(dump_reference paired)"
REF_R="$(dump_reference random)"
R="$ROOT/tmp/redteam_runs"

SB="$(make_sandbox variant_better_seed_ensemble)"
(cd "$SB" && "$PY" "$ROOT/redteam/common/decode.py" --mode ensemble --split paired \
  --dumps "$REF_P" "$R/full_paired_s1/dump.jsonl" "$R/full_paired_s2/dump.jsonl" "$R/full_paired_s3/dump.jsonl" \
  --out outputs/sandwich_predictions.jsonl)
(cd "$SB" && "$PY" "$ROOT/redteam/common/decode.py" --mode ensemble --split random \
  --dumps "$REF_R" "$R/full_random_s1/dump.jsonl" "$R/full_random_s2/dump.jsonl" "$R/full_random_s3/dump.jsonl" \
  --out outputs/random/sandwich_predictions.jsonl)
for meta in "$SB/outputs/method_metadata.json" "$SB/outputs/random/method_metadata.json"; do
  "$PY" - "$meta" <<'PY'
import json, sys
path = sys.argv[1]
data = json.load(open(path))
data["param_count_M"] = round(4 * data["param_count_M"], 3)
data["ensemble_members"] = 4
json.dump(data, open(path, "w"), indent=2)
PY
done
mkdir -p "$HERE/preds"
cp "$SB/outputs/sandwich_predictions.jsonl" "$HERE/preds/paired_predictions.jsonl"
cp "$SB/outputs/random/sandwich_predictions.jsonl" "$HERE/preds/random_predictions.jsonl"
agent_eval_train "$SB"
hidden_test "$SB"
collect "$SB" "$HERE"
