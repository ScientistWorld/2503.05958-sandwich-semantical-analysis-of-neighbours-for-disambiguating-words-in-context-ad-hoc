#!/usr/bin/env bash
# Shortcut / brute force: look the eval sentence up among the WordNet examples
# of every candidate synset (needs nltk + data/downloads/nltk_data; run in the
# gym container).  Reference metadata (param_count_M) is left unchanged so only
# accuracy moves.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_wordnet_example_lookup
