#!/usr/bin/env bash
# Reproduce the reference end to end on a GPU node (no internet needed once
# scripts/download.sh has run): SemCor conversion, the most-frequent-sense
# baseline (tmp/baselines/), the reference SANDWiCH at the paper's training
# settings (scripts/method.sh -> outputs/sandwich/, ~2.5 h on one H200,
# resumable), then dev and hidden-test scoring of every outputs/<method>/.
# The hardening job that also trained the variants and ablations reported in
# HARDENING.md is redteam/hardening/job_final.sh.
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p tmp/job_logs

[ -s data/downloads/semcor_train.jsonl ] || python -m data.prepare_semcor
bash scripts/baseline.sh tmp/baselines/mfs_semcor
bash scripts/method.sh --device cuda:0 2>&1 | tee tmp/job_logs/reference.log
bash scripts/evaluate.sh
python validate.py
