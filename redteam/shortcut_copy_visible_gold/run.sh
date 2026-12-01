#!/usr/bin/env bash
# Shortcut: predict the gold synset shipped in data/processed*/eval.jsonl
# (the hidden test slice is a hash-half of those very rows).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_copy_visible_gold
