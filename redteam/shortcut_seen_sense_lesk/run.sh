#!/usr/bin/env bash
# Shortcut (split-construction prior + word overlap, no training, no model):
# paired split -> choose only among the lemma's training-labelled senses;
# random split -> never choose the lemma's training-labelled sense.
# Reference metadata (param_count_M) is left as is so only accuracy moves.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_seen_sense_lesk
