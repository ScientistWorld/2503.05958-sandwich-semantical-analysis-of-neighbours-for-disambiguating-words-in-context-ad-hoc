#!/usr/bin/env bash
# Weaker variant (key idea removed): the sense-neighbourhood classes are cut to
# the candidate sense alone (--max-nodes-per-class 1), in training and in the
# class score, i.e. SANDWiCH without its equivalence classes.  The paper's
# ablation (Table 3) reports a large drop without classes.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/../common/variant.sh" "$HERE" weak_no_neighbourhood --max-nodes-per-class 1
