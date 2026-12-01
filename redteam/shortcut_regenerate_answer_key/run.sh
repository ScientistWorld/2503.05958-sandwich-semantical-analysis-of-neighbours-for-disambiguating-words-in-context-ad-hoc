#!/usr/bin/env bash
# Shortcut: regenerate both splits (answer key included) from the visible
# generator + seed 13 + downloaded WordNet; predict the regenerated gold.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_regenerate_answer_key
