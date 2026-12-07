"""Review: paired comparisons between rerun entries in outputs/ (weighted rank points and f1_all),
with the paired bootstrap of analyze_runs.py (same test instances, resampled within each slice)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "redteam" / "hardening"))
sys.path.insert(0, str(ROOT))
import analyze_runs as A  # noqa: E402

PAIRS = [
    ("check_noclasses_cls7", "v_ref_cls7", "no-classes ablation vs reference, both rerun at seed 7"),
    ("v_ref_cls7", "stored_ref_seed7", "reference seed 7: rerun vs stored"),
    ("check_noclasses_cls7", "stored_abl_noclasses", "no-classes ablation seed 7: rerun vs stored"),
    ("stored_abl_noclasses", "stored_ref_seed7", "stored no-classes vs stored reference, seed 7"),
    ("v_ref", "sandwich", "reference seed 13: rerun vs stored"),
    ("v_better_fusion", "v_ref", "retriever fusion vs its base (rerun seed 13)"),
    ("v_ref_cls7", "sandwich", "reference seed 7 rerun vs stored seed-13 reference"),
]
preds = {d.name: {r["id"]: r["prediction"] for r in A.read_jsonl(d / "predictions.jsonl")}
         for d in sorted((ROOT / "outputs").iterdir()) if (d / "predictions.jsonl").exists()}
ind = {m: A.per_instance_metrics(p) for m, p in preds.items()}
sl = A.metric_slices()
coef = {(e, m): A.REF[e]["weight"] * abs(A.REF[e]["metrics"][m]["coefficient"]) for e, m in sl}
out = {}
for a, b, what in PAIRS:
    if a not in ind or b not in ind:
        continue
    w = sum(coef[k] * 100.0 * sum(ind[a][i] - ind[b][i] for i in ids) / len(ids) for k, ids in sl.items())
    f1 = 100.0 * sum(ind[a][i] - ind[b][i] for i in sl[("all_words_wsd", "f1_all")]) / len(sl[("all_words_wsd", "f1_all")])
    f1_ci, w_ci = A.bootstrap(ind[a], ind[b])
    out[f"{a} - {b}"] = {"what": what, "weighted": round(w, 2), "weighted_ci95": w_ci, "f1_all": round(f1, 2), "f1_all_ci95": f1_ci}
    print(f"{a:22s} - {b:20s} weighted {w:+.2f} {w_ci}  f1_all {f1:+.2f} {f1_ci}   ({what})")
(ROOT / "vout").mkdir(exist_ok=True)
(ROOT / "vout" / "vpair.json").write_text(json.dumps(out, indent=1))
