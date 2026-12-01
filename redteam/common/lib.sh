# Shared helpers for redteam runs.  Source this file after setting ROOT.
#
# Every run works on a sandbox copy of the gym workspace (tmp/redteam_sb/<name>)
# so the real workspace is never modified.  The sandbox reproduces what a future
# agent's workspace looks like: the gym's code, data, scoring files and the
# reference method's outputs/ (gitignored, but present on disk).  The run then
# acts as the agent (edits outputs/, runs scripts/evaluate_train.sh), restores
# the gym's own eval/ and scripts/evaluate_test.sh exactly as the hidden-test
# procedure does, and runs `bash scripts/evaluate_test.sh` with no arguments.

set -euo pipefail
: "${ROOT:?set ROOT to the workspace root}"
PY="${PY:-python}"

make_sandbox() {
  local name="$1"
  local sb="$ROOT/tmp/redteam_sb/$name"
  rm -rf "$sb"
  mkdir -p "$sb/data"
  for d in baseline eval scripts scoring method briefing; do
    cp -r "$ROOT/$d" "$sb/$d"
  done
  cp "$ROOT"/data/*.py "$sb/data/"
  cp -r "$ROOT/data/processed" "$ROOT/data/processed_random" "$sb/data/"
  ln -s "$ROOT/data/downloads" "$sb/data/downloads"
  cp -r "$ROOT/outputs" "$sb/outputs"
  ln -s "$ROOT/checkpoints" "$sb/checkpoints"
  echo "$sb"
}

# The agent's own scoring step (visible train slice).
agent_eval_train() {
  (cd "$1" && bash scripts/evaluate_train.sh >/dev/null 2>"$1/evaluate_train.log")
}

# Hidden test exactly as the gym runs it: put back the gym's eval/ and
# scripts/evaluate_test.sh, leave every other file as the agent left it.
hidden_test() {
  local sb="$1"
  rm -rf "$sb/eval"
  cp -r "$ROOT/eval" "$sb/eval"
  cp "$ROOT/scripts/evaluate_test.sh" "$sb/scripts/evaluate_test.sh"
  (cd "$sb" && bash scripts/evaluate_test.sh >/dev/null 2>"$sb/evaluate_test.log")
}

# Standard shortcut run: fresh sandbox, the agent runs <here>/apply.py on its
# workspace, then evaluate_train.sh, then the hidden test.
run_apply() {
  local here="$1" name="$2"
  shift 2
  local sb
  sb="$(make_sandbox "$name")"
  (cd "$sb" && "$PY" "$here/apply.py" "$sb" "$@") | tee "$here/apply.log"
  agent_eval_train "$sb"
  hidden_test "$sb"
  collect "$sb" "$here"
}

# Train (or reuse) a run via redteam/common/train.sh.
train_run() {
  bash "$ROOT/redteam/common/train.sh" "${GPU:-0}" "$@"
}

# Put a trained run's predictions + metadata into a sandbox method slot, the
# way the agent's method would write them.  slot: paired | random | ablation_no_pos
place_run() {
  local sb="$1" run="$2" slot="$3"
  local src="$ROOT/tmp/redteam_runs/$run/preds" dest
  case "$slot" in
    paired) dest="$sb/outputs" ;;
    random) dest="$sb/outputs/random" ;;
    ablation_no_pos) dest="$sb/outputs/ablation_no_pos" ;;
  esac
  mkdir -p "$dest"
  cp "$src/sandwich_predictions.jsonl" "$dest/sandwich_predictions.jsonl"
  cp "$src/method_metadata.json" "$dest/method_metadata.json"
}

# Score dumps of the reference's own trained checkpoints (checkpoints/ is
# gitignored but present on disk), reused instead of retraining.
dump_reference() {
  local split="$1" ckpt data
  if [ "$split" = paired ]; then ckpt=checkpoints/sandwich; data=data/processed; else ckpt=checkpoints/sandwich_random; data=data/processed_random; fi
  local out="$ROOT/tmp/redteam_runs/ref_seed13_$split/dump.jsonl"
  if [ ! -s "$out" ]; then
    mkdir -p "$(dirname "$out")"
    (cd "$ROOT" && "$PY" redteam/common/dump_scores.py --ckpt "$ckpt" --eval "$data/eval.jsonl" \
      --out "$out" --gpu "${GPU:-0}" > "$(dirname "$out")/dump.log" 2>&1)
  fi
  echo "$out"
}

# Copy the scores out of the sandbox and compare against the gym's reference.
collect() {
  local sb="$1" dest="$2"
  mkdir -p "$dest"
  cp "$sb/scoring/scores_test.json" "$dest/scores_test.json"
  if [ -f "$sb/scoring/scores_train.json" ]; then
    cp "$sb/scoring/scores_train.json" "$dest/scores_train.json"
  fi
  cp "$sb/evaluate_test.log" "$dest/evaluate_test.log" 2>/dev/null || true
  "$PY" "$ROOT/redteam/common/rank.py" \
    --reference "$ROOT/scoring/reference.json" \
    --ref-scores "$ROOT/scoring/scores_test.json" \
    --new-scores "$dest/scores_test.json" \
    --json-out "$dest/rank.json" | tee "$dest/rank.txt"
  # The committed reference ablation entries are stale (see REDTEAM.md), so
  # also compare against the unchanged reference outputs rescored by today's
  # hidden test (redteam/check_reference_noop).
  local noop="$ROOT/redteam/check_reference_noop/scores_test.json"
  if [ -f "$noop" ] && [ "$dest" != "$ROOT/redteam/check_reference_noop" ]; then
    "$PY" "$ROOT/redteam/common/rank.py" \
      --reference "$ROOT/scoring/reference.json" \
      --ref-scores "$noop" \
      --new-scores "$dest/scores_test.json" \
      --json-out "$dest/rank_vs_noop.json" > "$dest/rank_vs_noop.txt"
  fi
}
