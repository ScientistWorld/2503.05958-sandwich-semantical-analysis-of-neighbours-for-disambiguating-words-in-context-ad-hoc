#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/download.sh
rm -rf checkpoints/sandwich
rm -f outputs/sandwich_predictions.jsonl outputs/mfs_predictions.jsonl scoring/scores.json scoring/baseline_scores.json
python -m data.sandwich_data --out data/processed --nltk-data data/downloads/nltk_data --max-per-pos 180 --split-strategy paired
./scripts/baseline.sh
./scripts/method.sh --epochs 5 --batch-size 16 --max-train-pairs 50000 --max-nodes-per-class 6
./scripts/evaluate.sh
python validate.py --compare
