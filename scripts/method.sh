#!/usr/bin/env bash
# Reference SANDWiCH run: trains on SemCor, predicts every dev and test
# instance into outputs/sandwich/predictions.jsonl (the primary submission
# slot).  Extra arguments are passed to method/sandwich.py.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -s data/downloads/semcor_train.jsonl ] || python -m data.prepare_semcor
python -m method.sandwich \
  --retrieval-model data/downloads/deberta-v3-xsmall \
  --class-model data/downloads/deberta-v3-small \
  --epochs 2 --batch-size 64 --lr 2e-5 \
  --max-class-pairs 800000 --negative-ratio 1.0 \
  --max-nodes-per-class 6 --top-k 30 --seed 13 \
  --checkpoint-dir checkpoints/sandwich --keep-checkpoints \
  --out-dir outputs/sandwich \
  "$@"
