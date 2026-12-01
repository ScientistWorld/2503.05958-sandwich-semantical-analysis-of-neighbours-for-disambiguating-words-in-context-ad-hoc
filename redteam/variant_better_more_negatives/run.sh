#!/usr/bin/env bash
# Candidate better variant (more training data): keep up to 3 negative
# sentence/definition pairs per positive instead of 1 (the reference discards
# most negatives).  Same backbone, same parameter count.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/../common/variant.sh" "$HERE" better_neg3 --negative-ratio 3.0
