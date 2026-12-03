"""Compare the hardening job's runs against the reference on dev and test.

Reads tmp/runs/<name>/{predictions,scores_dump}.jsonl written by
scripts/run.sh, builds the post-hoc variants that only change how the saved
scores are combined, and reports for every run:
  * dev and test scores from the real scorers (eval/train, eval/test);
  * the weighted improvement over the reference, sum over experiments and
    metrics of weight * |coefficient| * (run - reference), in points;
  * a paired bootstrap (same test instances for both methods, 2000
    resamples) of the test f1_all difference and of the weighted sum.
Writes redteam/hardening/runs.json and prints a markdown table.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "tmp" / "runs"
POST = ROOT / "tmp" / "runs_posthoc"
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
KEY = json.loads((ROOT / "eval/test/test_key.json").read_text())["instances"]


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


DEV = {r["id"]: r for r in read_jsonl(ROOT / "data/wsd/dev.jsonl")}


def score_dir(outputs: Path, slice_: str) -> dict:
    mod = "eval.test.evaluate" if slice_ == "test" else "eval.train.evaluate"
    out = outputs.parent / f"{outputs.name}_scores_{slice_}.json"
    subprocess.run([sys.executable, "-m", mod, "--outputs-dir", str(outputs), "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    return json.loads(out.read_text())["experiments"]


def weighted(scores: dict, method: str, ref: str = "sandwich") -> float:
    total = 0.0
    for exp, spec in REF.items():
        for m, mdef in spec["metrics"].items():
            a = scores[exp]["results"][method][m]
            b = scores[exp]["results"][ref][m]
            sign = 1 if mdef["higher_is_better"] else -1
            total += spec["weight"] * abs(mdef["coefficient"]) * sign * (a - b)
    return total


def per_instance_metrics(pred: dict) -> dict:
    """Instance-level indicator table so bootstrap resamples reuse the test key."""
    return {i: pred.get(i) in inst["gold"] for i, inst in KEY.items()}


def metric_slices():
    words = [i for i, k in KEY.items() if k["source"] in {"senseval2", "senseval3", "semeval2007", "semeval2013", "semeval2015"}]
    sl = {
        ("all_words_wsd", "f1_all"): words,
        ("all_words_wsd", "f1_nouns"): [i for i in words if KEY[i]["pos"] == "n"],
        ("all_words_wsd", "f1_verbs"): [i for i in words if KEY[i]["pos"] == "v"],
        ("all_words_wsd", "f1_adjectives"): [i for i in words if KEY[i]["pos"] == "a"],
        ("all_words_wsd", "f1_adverbs"): [i for i in words if KEY[i]["pos"] == "r"],
        ("rare_and_hard_wsd", "f1_non_first_sense"): [i for i, k in KEY.items() if k["candidates"][0] not in k["gold"]],
        ("rare_and_hard_wsd", "f1_first_sense"): [i for i, k in KEY.items() if k["candidates"][0] in k["gold"]],
        ("rare_and_hard_wsd", "f1_42d"): [i for i, k in KEY.items() if k["source"] == "42D"],
        ("rare_and_hard_wsd", "f1_hard_en"): [i for i, k in KEY.items() if k["hard"]],
        ("rare_and_hard_wsd", "f1_s10"): [i for i, k in KEY.items() if k["source"] == "semeval2010"],
    }
    return sl


def bootstrap(a: dict, b: dict, n: int = 2000, seed: int = 0):
    """Paired bootstrap over test instances (resampled within each slice)."""
    rng = random.Random(seed)
    sl = metric_slices()
    coef = {(e, m): REF[e]["weight"] * abs(REF[e]["metrics"][m]["coefficient"]) for e, m in sl}
    diffs_w, diffs_f1 = [], []
    for _ in range(n):
        tot = 0.0
        for k, ids in sl.items():
            sample = [ids[rng.randrange(len(ids))] for _ in ids]
            d = 100.0 * sum(a[i] - b[i] for i in sample) / len(sample)
            tot += coef[k] * d
            if k == ("all_words_wsd", "f1_all"):
                diffs_f1.append(d)
        diffs_w.append(tot)

    def ci(x):
        x = sorted(x)
        return [round(x[int(0.025 * len(x))], 2), round(x[int(0.975 * len(x)) - 1], 2)]

    return ci(diffs_f1), ci(diffs_w)


def posthoc():
    """Variants that only recombine scores saved by the runs."""
    shutil.rmtree(POST, ignore_errors=True)
    POST.mkdir(parents=True)
    dumps = {n: {r["id"]: r for r in read_jsonl(RUNS / n / "scores_dump.jsonl")} for n in ["sandwich", "ref_seed7"] if (RUNS / n / "scores_dump.jsonl").exists()}
    made = {}
    if "sandwich" not in dumps:
        return made
    ref = dumps["sandwich"]

    def emit(name, choose):
        rows = [{"id": i, "prediction": choose(d)} for i, d in ref.items()]
        (POST / name).mkdir()
        (POST / name / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        made[name] = True

    def dev_acc(choose):
        return sum(choose(ref[i]) in DEV[i]["gold"] for i in DEV) / len(DEV)

    # (a) two-seed ensemble (2x parameters, over the gym's parameter budget)
    if "ref_seed7" in dumps:
        other = dumps["ref_seed7"]

        def ens(d):
            o = other[d["id"]]["class"]
            return max(d["class"], key=lambda c: d["class"][c] + o.get(c, 0.0))
        emit("posthoc_seed_ensemble_2x_params", ens)

    # (b) fuse retriever and class scores, weight tuned on dev
    def fuse(w):
        def f(d):
            co = dict(zip(d["candidates"], d["coarse"]))
            return max(d["class"], key=lambda c: d["class"][c] + w * co[c])
        return f
    best_w = max([0.0, 0.25, 0.5, 1.0, 2.0, 4.0], key=lambda w: dev_acc(fuse(w)))
    emit(f"posthoc_fuse_retriever_w{best_w}", fuse(best_w))

    # (c) WordNet sense-rank prior, weight tuned on dev
    def prior(w):
        def f(d):
            return max(d["class"], key=lambda c: d["class"][c] - w * math.log(1 + d["candidates"].index(c)))
        return f
    best_p = max([0.0, 0.05, 0.1, 0.2, 0.4, 0.8], key=lambda w: dev_acc(prior(w)))
    emit(f"posthoc_first_sense_prior_w{best_p}", prior(best_p))
    return made


def main() -> None:
    posthoc()
    staging = ROOT / "tmp" / "runs_all"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for src in list(RUNS.iterdir()) + (list(POST.iterdir()) if POST.exists() else []):
        if (src / "predictions.jsonl").exists():
            (staging / src.name).mkdir()
            shutil.copy(src / "predictions.jsonl", staging / src.name / "predictions.jsonl")
    test = score_dir(staging, "test")
    dev = score_dir(staging, "train")
    preds = {m: {r["id"]: r["prediction"] for r in read_jsonl(staging / m / "predictions.jsonl")} for m in test["all_words_wsd"]["results"] if (staging / m / "predictions.jsonl").exists()}
    ind = {m: per_instance_metrics(p) for m, p in preds.items()}
    table = {}
    for m in sorted(preds):
        row = {
            "dev_f1_all": dev["all_words_wsd"]["results"][m]["f1_all"],
            "test_f1_all": test["all_words_wsd"]["results"][m]["f1_all"],
            "test_f1_verbs": test["all_words_wsd"]["results"][m]["f1_verbs"],
            "test_f1_non_first_sense": test["rare_and_hard_wsd"]["results"][m]["f1_non_first_sense"],
            "test_f1_first_sense": test["rare_and_hard_wsd"]["results"][m]["f1_first_sense"],
            "test_f1_42d": test["rare_and_hard_wsd"]["results"][m]["f1_42d"],
            "test_f1_hard_en": test["rare_and_hard_wsd"]["results"][m]["f1_hard_en"],
            "test_f1_s10": test["rare_and_hard_wsd"]["results"][m]["f1_s10"],
            "dev_weighted_vs_ref": round(weighted(dev, m), 2),
            "test_weighted_vs_ref": round(weighted(test, m), 2),
        }
        if m != "sandwich" and "sandwich" in ind:
            f1_ci, w_ci = bootstrap(ind[m], ind["sandwich"])
            row["test_f1_all_diff_ci95"] = f1_ci
            row["test_weighted_diff_ci95"] = w_ci
        cfg = RUNS / m / "run_config.json"
        if cfg.exists():
            c = json.loads(cfg.read_text())
            row["param_count_M"] = c.get("param_count_M")
            row["seconds"] = c.get("seconds")
        table[m] = row
    (ROOT / "redteam/hardening/runs.json").write_text(json.dumps({"dev": dev, "test": test, "table": table}, indent=1) + "\n")
    cols = ["dev_f1_all", "test_f1_all", "test_f1_verbs", "test_f1_non_first_sense", "test_f1_first_sense", "test_f1_42d", "test_f1_hard_en", "test_f1_s10", "test_weighted_vs_ref", "test_weighted_diff_ci95", "param_count_M"]
    print("| run | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for m, row in table.items():
        print(f"| {m} | " + " | ".join(str(round(row[c], 2) if isinstance(row.get(c), float) else row.get(c, "")) for c in cols) + " |")


if __name__ == "__main__":
    main()
