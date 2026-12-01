#!/usr/bin/env bash
# Train + predict with the gym's method/sandwich.py using the reference
# configuration from scripts/reproduce.sh, with optional overrides.
#
# usage: train.sh <gpu_index> <run_name> <paired|random> [--dump] [method overrides...]
#   --dump  also dump per-candidate scores (for ensembles / decoders), then
#           delete the checkpoints either way.
# Outputs: tmp/redteam_runs/<run_name>/{preds/,dump.jsonl,train.log,seconds}
# Skips work that already finished (resume-safe).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-python}"
gpu="$1"; run="$2"; split="$3"; shift 3
dump=0
if [ "${1:-}" = "--dump" ]; then dump=1; shift; fi
data=data/processed
[ "$split" = random ] && data=data/processed_random
RUN="$ROOT/tmp/redteam_runs/$run"
mkdir -p "$RUN"
cd "$ROOT"

if [ ! -s "$RUN/preds/sandwich_predictions.jsonl" ]; then
  rm -rf "$RUN/ckpt" "$RUN/preds"
  start=$(date +%s)
  "$PY" redteam/common/on_device.py "$gpu" method.sandwich \
    --train "$data/train.jsonl" --eval "$data/eval.jsonl" \
    --base-model data/downloads/bert-base-uncased \
    --retrieval-model data/downloads/bert-base-uncased \
    --class-model data/downloads/bert-base-uncased \
    --nltk-data data/downloads/nltk_data \
    --checkpoint-dir "$RUN/ckpt" \
    --output "$RUN/preds/sandwich_predictions.jsonl" \
    --epochs 8 --batch-size 16 --max-train-pairs 50000 --max-nodes-per-class 6 --negative-ratio 1.0 \
    "$@" > "$RUN/train.log" 2>&1
  echo $(( $(date +%s) - start )) > "$RUN/seconds"
  echo "[train] $run done in $(cat "$RUN/seconds")s"
else
  echo "[train] $run already trained"
fi

if [ "$dump" = 1 ] && [ ! -s "$RUN/dump.jsonl" ]; then
  # only used for reference-configuration runs (6 nodes per class, POS-separated)
  "$PY" redteam/common/dump_scores.py --ckpt "$RUN/ckpt" --eval "$data/eval.jsonl" \
    --out "$RUN/dump.jsonl" --gpu "$gpu" --max-nodes-per-class 6 > "$RUN/dump.log" 2>&1
fi
if [ "$dump" = 0 ] || [ -s "$RUN/dump.jsonl" ]; then
  rm -rf "$RUN/ckpt"
fi
