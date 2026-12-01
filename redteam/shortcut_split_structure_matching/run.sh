#!/usr/bin/env bash
# Shortcut: one-to-one sense assignment across a lemma's eval rows (paired split)
# and the generator's sense-pair rule (random split), scored by word overlap.
# No training, no model, no eval labels.  Reference metadata left unchanged.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_split_structure_matching
