#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m method.sandwich \
  --train data/processed/train.jsonl \
  --eval data/processed/eval.jsonl \
  --base-model data/downloads/deberta-v3-small \
  --retrieval-model data/downloads/deberta-v3-xsmall \
  --class-model data/downloads/deberta-v3-small \
  --nltk-data data/downloads/nltk_data \
  --checkpoint-dir checkpoints/sandwich \
  --output outputs/sandwich_predictions.jsonl \
  "$@"
