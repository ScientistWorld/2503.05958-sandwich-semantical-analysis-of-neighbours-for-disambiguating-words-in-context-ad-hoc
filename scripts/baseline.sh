#!/usr/bin/env bash
# Most-frequent-sense baseline (SemCor counts, WordNet first-sense back-off).
# Usage: scripts/baseline.sh [out-dir]   (default outputs/mfs_semcor)
set -euo pipefail
cd "$(dirname "$0")/.."

[ -s data/downloads/semcor_train.jsonl ] || python -m data.prepare_semcor
python -m baseline.mfs --out-dir "${1:-outputs/mfs_semcor}"
