#!/usr/bin/env bash
# Score every outputs/<method>/predictions.jsonl.
# Always writes the dev-split scores (scoring/scores_train.json); when the
# hidden test scorer is present it also writes scoring/scores_test.json.
# scoring/scores.json mirrors the test scores when available, else dev.
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/evaluate_train.sh > /dev/null
cp scoring/scores_train.json scoring/scores.json
if [ -f eval/test/evaluate.py ] && [ -f eval/test/test_key.json ]; then
  bash scripts/evaluate_test.sh > /dev/null
  cp scoring/scores_test.json scoring/scores.json
fi
cat scoring/scores.json
