#!/usr/bin/env bash
set -euo pipefail
cd /home/user

# Validation-only job for artifacts produced by job 74e84464-9b4.
# Full regeneration remains available through scripts/reproduce.sh.
./scripts/evaluate.sh
python validate.py --compare
