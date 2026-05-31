#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m baseline.mfs --train data/processed/train.jsonl --eval data/processed/eval.jsonl --output outputs/mfs_predictions.jsonl
./scripts/evaluate.sh
