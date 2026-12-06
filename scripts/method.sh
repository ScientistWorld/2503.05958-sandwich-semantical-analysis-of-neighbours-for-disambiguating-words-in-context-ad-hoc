#!/usr/bin/env bash
# Reference SANDWiCH run at the paper's training settings (Section 3.2 and
# Table 7): DeBERTa-v3-xsmall retriever, two DeBERTa-v3-small class encoders,
# batch 64, 10 epochs, lr 2e-5, every sampled training pair, best dev epoch
# kept per encoder.  Trains on SemCor and predicts every dev and test instance
# into outputs/sandwich/predictions.jsonl (the primary submission slot).
# Resumable: rerunning with the same arguments continues an interrupted
# encoder from its last finished epoch.  Extra arguments go to
# method/sandwich.py.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -s data/downloads/semcor_train.jsonl ] || python -m data.prepare_semcor
python -m method.sandwich \
  --retrieval-model data/downloads/deberta-v3-xsmall \
  --class-model data/downloads/deberta-v3-small \
  --epochs 10 --batch-size 64 --lr 2e-5 \
  --max-class-pairs 0 --negative-ratio 1.0 \
  --max-nodes-per-class 6 --top-k 30 --seed 13 \
  --checkpoint-dir checkpoints/sandwich --keep-checkpoints \
  --out-dir outputs/sandwich \
  "$@"
