#!/usr/bin/env bash
# End-to-end reproduction of the reference: fetch data and weights, convert
# SemCor, run the MFS baseline (tmp/baselines/), train + predict SANDWiCH
# (outputs/sandwich/) and score dev and test.
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/download.sh
[ -s data/downloads/semcor_train.jsonl ] || python -m data.prepare_semcor
./scripts/baseline.sh tmp/baselines/mfs_semcor
./scripts/method.sh "$@"
./scripts/evaluate.sh
python validate.py
