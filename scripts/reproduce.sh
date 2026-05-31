#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/download.sh
rm -f outputs/sandwich_predictions.jsonl outputs/mfs_predictions.jsonl scoring/scores.json scoring/baseline_scores.json
python -m data.sandwich_data --out data/processed --nltk-data data/downloads/nltk_data --max-per-pos 180
./scripts/baseline.sh
./scripts/method.sh --epochs 2 --batch-size 8 --max-train-pairs 5000
./scripts/evaluate.sh
python validate.py --compare
