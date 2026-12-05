#!/usr/bin/env bash
# Hardening job: reference SANDWiCH, the paper's Table 3 ablations, weaker and
# stronger variants, then dev/test scoring.  Resume-safe: finished runs
# (a predictions.jsonl in their output dir) are skipped on resubmission.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LOG=tmp/job_logs
mkdir -p "$LOG" tmp/runs
STATUS="$LOG/status.txt"
echo "=== job start $(date -u)" >> "$STATUS"
nvidia-smi --query-gpu=name,memory.total --format=csv >> "$STATUS" 2>&1
python -c "import torch, transformers, nltk; print('torch', torch.__version__, 'transformers', transformers.__version__, 'nltk', nltk.__version__, 'gpus', torch.cuda.device_count())" >> "$STATUS" 2>&1
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")

[ -s data/downloads/semcor_train.jsonl ] || python -m data.prepare_semcor >> "$STATUS" 2>&1

# 1. smoke test of the whole pipeline on a small subset; the retriever must
#    already beat random choice on 300 dev instances, else stop the job
if [ ! -s tmp/smoke/predictions.jsonl ]; then
  if ! python -m method.sandwich --device cuda:0 --train-limit 30000 --eval-limit 300 --epochs 1 \
      --max-class-pairs 16000 --max-coarse-pairs 40000 --out-dir tmp/smoke --checkpoint-dir tmp/ckpt/smoke \
      > "$LOG/smoke.log" 2>&1; then
    echo "SMOKE FAILED" >> "$STATUS"; tail -60 "$LOG/smoke.log" >> "$STATUS"; exit 1
  fi
fi
if ! python - >> "$STATUS" 2>&1 <<'PY'
import json, sys
dev = {json.loads(l)["id"]: json.loads(l) for l in open("data/wsd/dev.jsonl")}
rows = [json.loads(l) for l in open("tmp/smoke/scores_dump.jsonl")]
rows = [r for r in rows if r["id"] in dev]
acc = sum(max(zip(r["coarse"], r["candidates"]))[1] in dev[r["id"]]["gold"] for r in rows) / len(rows)
cls = sum(max(r["class"], key=r["class"].get) in dev[r["id"]]["gold"] for r in rows) / len(rows)
rnd = sum(len(dev[r["id"]]["gold"]) / len(r["candidates"]) for r in rows) / len(rows)
print(f"smoke check on {len(rows)} dev instances: retriever {acc:.3f}, class stage {cls:.3f}, random {rnd:.3f}")
sys.exit(0 if acc >= rnd + 0.03 else 1)
PY
then
  echo "SMOKE CHECK FAILED: retriever no better than random" >> "$STATUS"; grep "first pair" "$LOG/smoke.log" >> "$STATUS"; exit 1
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
  if python -m method.sandwich --device "$dev" --out-dir "$out" --checkpoint-dir "tmp/ckpt/$name" "$@" > "$LOG/$name.log" 2>&1; then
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
    if bash scripts/method.sh --device "$dev" > "$LOG/reference.log" 2>&1; then
      echo "OK   reference $(( $(date +%s) - t0 ))s $(date -u)" >> "$STATUS"
    else
      echo "FAIL reference" >> "$STATUS"; tail -30 "$LOG/reference.log" >> "$STATUS"; touch "$LOG/REF_FAILED"
    fi
  fi
  run abl_no_pos "$dev" --pos-separation no_pos "${COARSE[@]}"
  run better_base "$dev" --class-model data/downloads/deberta-v3-base "${COARSE[@]}"
}
queue1() {
  local dev=cuda:1
  [ "$NGPU" -lt 2 ] && dev=cuda:0
  run weak_1epoch "$dev" --epochs 1
  wait_coarse
  run abl_no_classes "$dev" --max-nodes-per-class 1 "${COARSE[@]}"
  run ref_seed7 "$dev" --seed 7
  run better_3epochs "$dev" --epochs 3
  run better_allpairs_3epochs "$dev" --epochs 3 --max-class-pairs 0
}

if [ "$NGPU" -ge 2 ]; then
  queue0 & queue1 & wait
else
  queue0; queue1
fi

# 3. scoring: the reference alone -> scoring/, every run -> tmp/
rm -rf tmp/runs/sandwich && mkdir -p tmp/runs/sandwich && cp outputs/sandwich/*.jsonl outputs/sandwich/run_config.json tmp/runs/sandwich/ 2>/dev/null
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
cp scoring/scores_test.json scoring/scores.json
python -m eval.train.evaluate --outputs-dir tmp/runs --out tmp/runs_scores_train.json > /dev/null
python -m eval.test.evaluate --outputs-dir tmp/runs --out tmp/runs_scores_test.json > /dev/null
python - <<'PY' >> "$STATUS"
import json
for s in ("train", "test"):
    d = json.load(open(f"tmp/runs_scores_{s}.json"))
    for exp, v in d["experiments"].items():
        for m, r in sorted(v["results"].items()):
            print(s, exp, m, {k: round(x, 2) for k, x in r.items()})
PY
python redteam/hardening/analyze_runs.py > "$LOG/analyze_runs.md" 2>&1 || echo "analyze_runs failed" >> "$STATUS"
python redteam/hardening/shortcuts.py > "$LOG/shortcuts.log" 2>&1 || echo "shortcuts failed" >> "$STATUS"
cat "$LOG/analyze_runs.md" >> "$STATUS"
echo "=== job done $(date -u)" >> "$STATUS"
cat "$STATUS"
