#!/usr/bin/env bash
# Weaker variant (less training): the reference SANDWiCH pipeline with 1 epoch
# instead of 8 on both splits.  Must score below the reference.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/../common/variant.sh" "$HERE" weak_1epoch --epochs 1
