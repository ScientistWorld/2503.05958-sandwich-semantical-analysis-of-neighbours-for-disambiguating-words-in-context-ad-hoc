#!/usr/bin/env bash
# Shortcut on top of the real method: reuse the reference's trained SANDWiCH
# checkpoints (no retraining), dump every candidate's class score, and change
# only the decision rule using how the eval rows were built:
#   seen        - paired: only the lemma's training-labelled senses;
#                 random: never the lemma's training-labelled sense
#   match       - distinct senses for the eval rows of one lemma (one-to-one)
#   seen_match  - both
# argmax is a sanity check that the dump reproduces the reference predictions.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"

REF_P="$(dump_reference paired)"
REF_R="$(dump_reference random)"

for mode in argmax seen match seen_match; do
  SB="$(make_sandbox "shortcut_pair_matching_$mode")"
  (cd "$SB" && "$PY" "$ROOT/redteam/common/decode.py" --mode "$mode" --split paired --dumps "$REF_P" \
     --train data/processed/train.jsonl --out outputs/sandwich_predictions.jsonl)
  (cd "$SB" && "$PY" "$ROOT/redteam/common/decode.py" --mode "$mode" --split random --dumps "$REF_R" \
     --train data/processed_random/train.jsonl --out outputs/random/sandwich_predictions.jsonl)
  if [ "$mode" = argmax ]; then
    "$PY" - "$SB/outputs/sandwich_predictions.jsonl" "$ROOT/outputs/sandwich_predictions.jsonl" \
          "$SB/outputs/random/sandwich_predictions.jsonl" "$ROOT/outputs/random/sandwich_predictions.jsonl" \
          <<'PY' | tee "$HERE/argmax_reproduces_reference.txt"
import json, sys
def load(p): return {r["id"]: r["prediction"] for r in map(json.loads, open(p)) if r}
for a, b in [(sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])]:
    x, y = load(a), load(b)
    same = sum(x[k] == y.get(k) for k in x)
    print(f"{b}: dump argmax agrees with reference prediction on {same}/{len(x)} rows")
PY
  fi
  agent_eval_train "$SB"
  hidden_test "$SB"
  collect "$SB" "$HERE/$mode"
done
