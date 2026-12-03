#!/usr/bin/env bash
# Hidden-test scores for every outputs/<method>/predictions.jsonl -> scoring/scores_test.json
set -euo pipefail
cd "$(dirname "$0")/.."

python -m eval.test.evaluate --outputs-dir outputs --out scoring/scores_test.json
