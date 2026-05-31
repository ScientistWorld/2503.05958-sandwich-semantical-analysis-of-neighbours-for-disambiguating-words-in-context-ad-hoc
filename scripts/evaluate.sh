#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python -m eval.evaluate \
  --sandwich outputs/sandwich_predictions.jsonl \
  --mfs outputs/mfs_predictions.jsonl \
  --out scoring/scores.json
