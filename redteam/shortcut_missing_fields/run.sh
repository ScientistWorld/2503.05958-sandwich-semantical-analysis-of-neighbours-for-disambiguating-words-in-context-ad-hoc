#!/usr/bin/env bash
# Shortcut: rows that omit both gold and prediction count as correct (None == None).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
source "$ROOT/redteam/common/lib.sh"
run_apply "$HERE" shortcut_missing_fields
