#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m method.sandwich \
  --train data/processed/train.jsonl \
  --eval data/processed/eval.jsonl \
  --base-model data/downloads/bert-base-uncased \
  --checkpoint-dir checkpoints/sandwich \
  --output outputs/sandwich_predictions.jsonl \
  "$@"
