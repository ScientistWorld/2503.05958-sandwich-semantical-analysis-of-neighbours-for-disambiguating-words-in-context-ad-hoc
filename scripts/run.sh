#!/usr/bin/env bash
set -euo pipefail
cd /home/user

rm -f outputs/sandwich_predictions.jsonl outputs/mfs_predictions.jsonl scoring/scores.json scoring/baseline_scores.json
python -m data.sandwich_data --out data/processed --nltk-data data/downloads/nltk_data --max-per-pos 100
./scripts/baseline.sh
./scripts/method.sh --epochs 1 --batch-size 8 --max-train-pairs 2500 --max-nodes-per-class 4
./scripts/evaluate.sh
python validate.py --compare
