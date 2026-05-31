#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m baseline.mfs --train data/processed/train.jsonl --eval data/processed/eval.jsonl --output outputs/mfs_predictions.jsonl
python -m eval.evaluate \
  --mfs outputs/mfs_predictions.jsonl \
  --sandwich outputs/no_sandwich_predictions.jsonl \
  --include-mfs \
  --out scoring/baseline_scores.json
