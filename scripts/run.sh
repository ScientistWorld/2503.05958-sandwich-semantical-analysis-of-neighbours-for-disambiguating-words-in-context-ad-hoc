#!/usr/bin/env bash
# Final hardening job: the reference SANDWiCH at the paper's training settings
# (scripts/method.sh: 10 epochs, every pair, best dev epoch), a second seed,
# the weaker variant and the paper's Table 3 ablations at the same settings,
# then dev/test scoring of the reference alone (scoring/) and of every run,
# post-hoc variant and shortcut (tmp/, redteam/hardening/).
# Resume-safe: finished runs (a predictions.jsonl) are skipped and an
# interrupted encoder resumes from its last finished epoch.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=tmp/job_logs_v2
mkdir -p "$LOG" tmp/runs
STATUS="$LOG/status.txt"
JOB_T0=$(date +%s)
echo "=== job start $(date -u)" >> "$STATUS"
nvidia-smi --query-gpu=name,memory.total --format=csv >> "$STATUS" 2>&1
python -c "import torch, transformers, nltk; print('torch', torch.__version__, 'transformers', transformers.__version__, 'nltk', nltk.__version__, 'gpus', torch.cuda.device_count())" >> "$STATUS" 2>&1
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")

[ -s data/downloads/semcor_train.jsonl ] || python -m data.prepare_semcor >> "$STATUS" 2>&1

# 1. smoke test on a small subset, run in two halves to exercise the resume
#    path (exit code 3 after the first epoch of the first encoder), with dev
#    epoch selection on; the retriever must beat random choice on dev
SMOKE=(--device cuda:0 --train-limit 30000 --eval-limit 300 --epochs 2 --max-class-pairs 16000
       --max-coarse-pairs 40000 --out-dir tmp/smoke_v2 --checkpoint-dir tmp/ckpt/smoke_v2)
if [ ! -s tmp/smoke_v2/predictions.jsonl ]; then
  python -m method.sandwich "${SMOKE[@]}" --stop-after-epochs 1 > "$LOG/smoke_a.log" 2>&1
  rc=$?
  if [ "$rc" -ne 3 ]; then echo "SMOKE A FAILED (rc=$rc, expected 3)" >> "$STATUS"; tail -40 "$LOG/smoke_a.log" >> "$STATUS"; exit 1; fi
  if ! python -m method.sandwich "${SMOKE[@]}" > "$LOG/smoke_b.log" 2>&1; then
    echo "SMOKE B FAILED" >> "$STATUS"; tail -40 "$LOG/smoke_b.log" >> "$STATUS"; exit 1
  fi
  grep -h "resuming after\|dev accuracy\|keeping epoch\|dev selection" "$LOG/smoke_a.log" "$LOG/smoke_b.log" >> "$STATUS"
  grep -q "resuming after epoch 1" "$LOG/smoke_b.log" || { echo "SMOKE: resume path not exercised" >> "$STATUS"; exit 1; }
fi
if ! python - >> "$STATUS" 2>&1 <<'PY'
import json, sys
dev = {json.loads(l)["id"]: json.loads(l) for l in open("data/wsd/dev.jsonl")}
rows = [json.loads(l) for l in open("tmp/smoke_v2/scores_dump.jsonl")]
rows = [r for r in rows if r["id"] in dev]
acc = sum(max(zip(r["coarse"], r["candidates"]))[1] in dev[r["id"]]["gold"] for r in rows) / len(rows)
cls = sum(max(r["class"], key=r["class"].get) in dev[r["id"]]["gold"] for r in rows) / len(rows)
rnd = sum(len(dev[r["id"]]["gold"]) / len(r["candidates"]) for r in rows) / len(rows)
cfg = json.load(open("tmp/smoke_v2/run_config.json"))
print(f"smoke check on {len(rows)} dev instances: retriever {acc:.3f}, class stage {cls:.3f}, random {rnd:.3f}; selected {cfg['selected_epochs']}")
sys.exit(0 if acc >= rnd + 0.03 else 1)
PY
then
  echo "SMOKE CHECK FAILED" >> "$STATUS"; exit 1
fi
echo "smoke ok $(date -u)" >> "$STATUS"

# 2. most-frequent-sense baseline
python -m baseline.mfs --out-dir tmp/runs/mfs_semcor >> "$STATUS" 2>&1

run() {  # run <name> <device> [method args...]
  local name="$1" dev="$2"; shift 2
  local out="tmp/runs/$name"
  if [ -s "$out/predictions.jsonl" ]; then echo "skip $name (done)" >> "$STATUS"; return 0; fi
  local t0
  t0=$(date +%s)
  if python -m method.sandwich --device "$dev" --out-dir "$out" --checkpoint-dir "tmp/ckpt/$name" "$@" >> "$LOG/$name.log" 2>&1; then
    echo "OK   $name $(( $(date +%s) - t0 ))s $(date -u)" >> "$STATUS"
  else
    echo "FAIL $name $(( $(date +%s) - t0 ))s" >> "$STATUS"; tail -30 "$LOG/$name.log" >> "$STATUS"
  fi
}
wait_coarse() {
  for _ in $(seq 1 480); do
    [ -f checkpoints/sandwich/coarse/DONE ] && return 0
    [ -f "$LOG/REF_FAILED" ] && return 1
    sleep 30
  done
  return 1
}
COARSE=(--coarse-checkpoint checkpoints/sandwich/coarse)

queue0() {
  local dev=cuda:0
  if [ ! -s outputs/sandwich/predictions.jsonl ]; then
    local t0
    t0=$(date +%s)
    if bash scripts/method.sh --device "$dev" >> "$LOG/reference.log" 2>&1; then
      echo "OK   reference $(( $(date +%s) - t0 ))s $(date -u)" >> "$STATUS"
    else
      echo "FAIL reference" >> "$STATUS"; tail -30 "$LOG/reference.log" >> "$STATUS"; touch "$LOG/REF_FAILED"
    fi
  fi
  # optional (unranked paper ablation, ~2.7 h): only if it can finish in time
  if [ $(( $(date +%s) - JOB_T0 )) -lt 10000 ] || [ -d tmp/ckpt/abl_no_pos ]; then
    run abl_no_pos "$dev" --pos-separation no_pos "${COARSE[@]}"
  else
    echo "skip abl_no_pos (not enough time left in this job)" >> "$STATUS"
  fi
}
queue1() {
  local dev=cuda:1
  [ "$NGPU" -lt 2 ] && dev=cuda:0
  run weak_1epoch "$dev" --epochs 1
  run ref_seed7 "$dev" --seed 7
  wait_coarse && run abl_no_classes "$dev" --max-nodes-per-class 1 "${COARSE[@]}"
}

score_all() {  # reference alone -> scoring/; every run, post-hoc variant and shortcut -> tmp/, redteam/hardening/
  rm -rf tmp/runs/sandwich && mkdir -p tmp/runs/sandwich && cp outputs/sandwich/*.jsonl outputs/sandwich/run_config.json tmp/runs/sandwich/ 2>/dev/null
  bash scripts/evaluate_train.sh > /dev/null
  bash scripts/evaluate_test.sh > /dev/null
  cp scoring/scores_test.json scoring/scores.json
  python redteam/hardening/analyze_runs.py > "$LOG/analyze_runs.md" 2>&1 || echo "analyze_runs failed" >> "$STATUS"
  python redteam/hardening/shortcuts.py > "$LOG/shortcuts.log" 2>&1 || echo "shortcuts failed" >> "$STATUS"
  python validate.py > "$LOG/validate.log" 2>&1 || echo "validate.py failed" >> "$STATUS"
  echo "--- scoring $(date -u)" >> "$STATUS"
  cat "$LOG/analyze_runs.md" >> "$STATUS"
}

if [ "$NGPU" -ge 2 ]; then
  queue0 & Q0=$!
  queue1
  # required results first: wait for the reference, score, then wait for the optional ablation
  while [ ! -s outputs/sandwich/predictions.jsonl ] && [ ! -f "$LOG/REF_FAILED" ] && kill -0 "$Q0" 2>/dev/null; do sleep 60; done
  [ -s outputs/sandwich/predictions.jsonl ] && score_all
  wait "$Q0"
else
  queue0; queue1
fi
[ -s outputs/sandwich/predictions.jsonl ] && score_all
echo "=== job done $(date -u)" >> "$STATUS"
cat "$STATUS"
