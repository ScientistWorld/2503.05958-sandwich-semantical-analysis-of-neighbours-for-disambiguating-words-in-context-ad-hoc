#!/usr/bin/env bash
# Dev-split scores for every outputs/<method>/predictions.jsonl -> scoring/scores_train.json
set -euo pipefail
cd "$(dirname "$0")/.."

python -m eval.train.evaluate --outputs-dir outputs --out scoring/scores_train.json
