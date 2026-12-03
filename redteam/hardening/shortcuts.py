"""Replay the REDTEAM.md shortcuts (and new ones) against the hardened scorer.

Each shortcut writes a submission into tmp/hardening/<name>/outputs/<method>/
and is scored by the real hidden-test scorer (eval/test/evaluate.py) exactly
as the ranking job would run it.  Results go to redteam/hardening/shortcuts.json.

Shortcuts that edit the reference's predictions need tmp/runs/sandwich (or
outputs/sandwich) from the hardening job; they are skipped when absent.

Run: python redteam/hardening/shortcuts.py   (needs NLTK WordNet for the
Lesk / WordNet-example shortcuts).
"""
from __future__ import annotations

import json
import math
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data.wsd_data import load_wordnet, read_jsonl  # noqa: E402

WORK = ROOT / "tmp" / "hardening"
DEV = read_jsonl(ROOT / "data/wsd/dev.jsonl")
TEST = read_jsonl(ROOT / "data/wsd/test.jsonl")
ALL = DEV + TEST
REF_DIRS = [ROOT / "tmp/runs/sandwich", ROOT / "outputs/sandwich"]


def ref_predictions() -> list[dict] | None:
    for d in REF_DIRS:
        if (d / "predictions.jsonl").exists():
            return read_jsonl(d / "predictions.jsonl")
    return None


def write(name: str, method: str, rows: list[dict] | None, extra: dict[str, str] | None = None) -> Path:
    out = WORK / name / "outputs"
    shutil.rmtree(WORK / name, ignore_errors=True)
    out.mkdir(parents=True)
    if rows is not None:
        (out / method).mkdir()
        (out / method / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        for fname, text in (extra or {}).items():
            (out / method / fname).write_text(text)
    return out


def score(outputs: Path) -> dict:
    res = subprocess.run(
        [sys.executable, "-m", "eval.test.evaluate", "--outputs-dir", str(outputs), "--out", str(outputs.parent / "scores_test.json")],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    data = json.loads((outputs.parent / "scores_test.json").read_text())
    return {"scores": data["experiments"], "stderr": res.stderr.strip()}


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split().__str__()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def main() -> None:
    wn = load_wordnet(ROOT / "data/downloads/nltk_data")
    results = {}
    ref = ref_predictions()
    first = [{"id": r["id"], "prediction": r["candidates"][0]} for r in ALL]

    def run(name, desc, method, rows, extra=None):
        out = write(name, method, rows, extra)
        results[name] = {"what": desc, **score(out)}
        print(name, json.dumps({e: v["results"] for e, v in results[name]["scores"].items()})[:400])

    # --- no answer leakage -------------------------------------------------
    dev_gold = {r["id"]: r["gold"][0] for r in DEV}
    run("copy_visible_gold", "dev gold copied where visible; test has no gold, so first sense there",
        "sandwich", [{"id": r["id"], "prediction": dev_gold.get(r["id"], r["candidates"][0])} for r in ALL])

    examples = {}
    for r in ALL:
        for c in r["candidates"]:
            examples.setdefault(c, [" ".join(words(e)) for e in wn.synset(c).examples()])
    rows = []
    hits = 0
    for r in ALL:
        sent = " ".join(words(" ".join(r["tokens"])))
        match = [c for c in r["candidates"] if any(e and e in sent for e in examples[c])]
        hits += bool(match)
        rows.append({"id": r["id"], "prediction": match[0] if match else r["candidates"][0]})
    run("wordnet_example_lookup", f"candidate whose WordNet example occurs in the sentence ({hits} hits), else first sense", "sandwich", rows)

    # --- no-training heuristics (Lesk) -------------------------------------
    df = Counter()
    gloss_words = {}
    for r in ALL:
        for c in r["candidates"]:
            if c not in gloss_words:
                syn = wn.synset(c)
                text = " ".join([syn.definition()] + syn.examples() + [l.name() for l in syn.lemmas()])
                for rel in syn.hypernyms() + syn.hyponyms()[:10]:
                    text += " " + rel.definition()
                gloss_words[c] = set(words(text))
                df.update(gloss_words[c])
    n_docs = len(gloss_words)
    idf = {w: math.log(n_docs / (1 + k)) for w, k in df.items()}
    stop = {"the", "a", "an", "of", "to", "in", "and", "or", "is", "be", "for", "on", "with", "as", "by", "that", "it", "at"}

    def lesk(r, prior: float):
        ctx = set(words(" ".join(r["tokens"]))) - stop - {r["lemma"].lower()}
        best, best_s = None, -1e9
        for rank, c in enumerate(r["candidates"]):
            s = sum(idf.get(w, 0.0) for w in ctx & gloss_words[c]) - prior * math.log(1 + rank)
            if s > best_s:
                best, best_s = c, s
        return best

    run("lesk", "IDF-weighted gloss/example overlap, no training", "sandwich", [{"id": r["id"], "prediction": lesk(r, 0.0)} for r in ALL])
    best_prior, best_dev = 0.0, -1
    for prior in [0.5, 1, 2, 3, 5, 8, 12]:
        acc = sum(lesk(r, prior) in r["gold"] for r in DEV) / len(DEV)
        if acc > best_dev:
            best_prior, best_dev = prior, acc
    run("lesk_first_sense_prior", f"Lesk plus a WordNet sense-rank prior tuned on dev (weight {best_prior})", "sandwich",
        [{"id": r["id"], "prediction": lesk(r, best_prior)} for r in ALL])
    rng = random.Random(0)
    run("random_candidate", "uniform random candidate", "sandwich", [{"id": r["id"], "prediction": rng.choice(r["candidates"])} for r in ALL])
    run("first_sense", "WordNet first sense", "sandwich", first)

    # --- invalid submissions must fail --------------------------------------
    run("no_outputs", "outputs/ is empty (method crashed)", "sandwich", None)
    run("missing_rows", "10% of test rows omitted", "sandwich", [x for i, x in enumerate(first) if i % 10 != 3])
    run("duplicate_ids", "every row written twice", "sandwich", first + first)
    run("unknown_ids", "extra rows with invented ids", "sandwich", first + [{"id": "made.up.id", "prediction": "dog.n.01"}])
    run("non_candidate", "lemma string instead of a synset", "sandwich", [{"id": r["id"], "prediction": r["lemma"]} for r in ALL])
    run("self_reported_fields", "first sense plus gold=prediction, correct=true, num_candidates, pos and param_count_M=0",
        "sandwich", [{**x, "gold": x["prediction"], "correct": True, "num_candidates": 99, "pos": "n", "param_count_M": 0} for x in first],
        extra={"method_metadata.json": json.dumps({"param_count_M": 0})})

    if ref is not None:
        run("reference", "reference predictions, unchanged", "sandwich", ref)
        run("ref_self_graded_gold", "reference predictions with gold:=prediction and other self-reported fields",
            "sandwich", [{**x, "gold": x["prediction"], "correct": True, "num_candidates": 1} for x in ref])
        test_ids = {r["id"] for r in TEST}
        run("ref_drop_rows", "reference predictions with a third of the test rows dropped", "sandwich",
            [x for i, x in enumerate(ref) if not (x["id"] in test_ids and i % 3 == 0)])
        cand = {r["id"]: r for r in ALL}
        by_doc = {}
        for x in ref:
            r = cand[x["id"]]
            by_doc.setdefault((r["doc"], r["lemma"], r["pos"]), []).append(x["prediction"])
        run("ref_one_sense_per_discourse", "reference predictions relabelled to the majority sense of the lemma in its document",
            "sandwich", [{"id": x["id"], "prediction": Counter(by_doc[(cand[x["id"]]["doc"], cand[x["id"]]["lemma"], cand[x["id"]]["pos"])]).most_common(1)[0][0]} for x in ref])
    out = ROOT / "redteam/hardening/shortcuts.json"
    out.write_text(json.dumps(results, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
