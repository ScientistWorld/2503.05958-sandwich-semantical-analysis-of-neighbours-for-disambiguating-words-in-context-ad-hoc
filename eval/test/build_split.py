"""Build the dev/test split of the English all-words WSD benchmark (run once).

This is the only code that sees the test answers.  It fetches the public
evaluation data from pinned commits, maps every gold sense key to a WordNet
3.0 synset, splits whole documents into a visible dev part and a hidden test
part, and writes

  data/wsd/dev.jsonl          dev inputs + gold synsets (visible to methods)
  data/wsd/test.jsonl         test inputs only (no gold)
  eval/test/test_key.json     test gold, candidate inventory and slice tags

Sources (Raganato et al. 2017 format):
  * SemEval-2007 (the paper's development set): HSLCY/GlossBERT mirror of the
    WSD Evaluation Framework.
  * ALLamended (Senseval-2, Senseval-3, SemEval-2013, SemEval-2015),
    S10amended (SemEval-2010), 42D and the hardEN instance list: Maru et al.
    (2022) benchmark, SapienzaNLP/wsd-hard-benchmark.

Usage (needs internet and NLTK WordNet):
  python -m eval.test.build_split --raw-dir tmp/wsd_raw
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from data.wsd_data import candidate_synsets, load_wordnet, parse_raganato, read_gold_keys, write_jsonl

GLOSSBERT = "https://raw.githubusercontent.com/HSLCY/GlossBERT/64d282d5bae75064fc1a0b35fae8b250538411ec"
HARD = "https://raw.githubusercontent.com/SapienzaNLP/wsd-hard-benchmark/74ff055519b3c426330df9974a6603a0e638a3db"
FILES = {
    "semeval2007.data.xml": f"{GLOSSBERT}/Evaluation_Datasets/semeval2007/semeval2007.data.xml",
    "semeval2007.gold.key.txt": f"{GLOSSBERT}/Evaluation_Datasets/semeval2007/semeval2007.gold.key.txt",
    "ALLamended.data.xml": f"{HARD}/wsd_hard_benchmark/ALLamended/ALLamended.data.xml",
    "ALLamended.gold.key.txt": f"{HARD}/wsd_hard_benchmark/ALLamended/ALLamended.gold.key.txt",
    "S10amended.data.xml": f"{HARD}/wsd_hard_benchmark/S10amended/S10amended.data.xml",
    "S10amended.gold.key.txt": f"{HARD}/wsd_hard_benchmark/S10amended/S10amended.gold.key.txt",
    "42D.data.xml": f"{HARD}/wsd_hard_benchmark/42D/42D.data.xml",
    "42D.gold.key.txt": f"{HARD}/wsd_hard_benchmark/42D/42D.gold.key.txt",
    "hardEN.gold.key.txt": f"{HARD}/wsd_hard_benchmark/hardEN/hardEN.gold.key.txt",
}
SPLIT_SALT = "sandwich-wsd-gym-v2"
DEV_MIN_SHARE = 0.25
DEV_MAX_SHARE = 0.40


def fetch(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        path = raw_dir / name
        if not path.exists():
            print(f"[build_split] fetching {url}", file=sys.stderr)
            urllib.request.urlretrieve(url, path)


def doc_rank(doc: str) -> str:
    return hashlib.sha256(f"{SPLIT_SALT}\t{doc}".encode()).hexdigest()


def choose_dev_docs(records: list[dict]) -> set[str]:
    """Per source, move whole documents to dev until it holds >= 25 % of rows."""
    by_source = defaultdict(Counter)
    for rec in records:
        by_source[rec["source"]][rec["doc"]] += 1
    dev_docs = set()
    for source, docs in sorted(by_source.items()):
        total = sum(docs.values())
        dev_n = 0
        ordered = sorted(docs, key=doc_rank)
        for doc in ordered:
            if dev_n / total >= DEV_MIN_SHARE:
                break
            if len(ordered) - len([d for d in ordered if d in dev_docs]) <= 1:
                break  # keep at least one document of every source in test
            if (dev_n + docs[doc]) / total <= DEV_MAX_SHARE:
                dev_docs.add(doc)
                dev_n += docs[doc]
    return dev_docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("tmp/wsd_raw"))
    parser.add_argument("--nltk-data", type=Path, default=Path("data/downloads/nltk_data"))
    parser.add_argument("--data-out", type=Path, default=Path("data/wsd"))
    parser.add_argument("--key-out", type=Path, default=Path("eval/test/test_key.json"))
    args = parser.parse_args()

    fetch(args.raw_dir)
    wn = load_wordnet(args.nltk_data)
    raw = args.raw_dir
    records = []
    gold = {}
    for stem, prefix in [("semeval2007", "semeval2007."), ("ALLamended", ""), ("S10amended", ""), ("42D", "")]:
        records += parse_raganato(raw / f"{stem}.data.xml", id_prefix=prefix)
        gold.update(read_gold_keys(raw / f"{stem}.gold.key.txt", id_prefix=prefix))
    hard_ids = set(read_gold_keys(raw / "hardEN.gold.key.txt"))

    rows = []
    for rec in records:
        rec["source"] = rec["id"].split(".")[0]
        cands = [s.name() for s in candidate_synsets(wn, rec["lemma"], rec["pos"])]
        golds = []
        for key in gold.get(rec["id"], []):
            name = wn.lemma_from_key(key).synset().name()
            if name in cands and name not in golds:
                golds.append(name)
        if not golds:
            print(f"[build_split] dropping {rec['id']}: gold not in inventory", file=sys.stderr)
            continue
        rec["candidates"] = cands
        rec["gold"] = golds
        rec["hard"] = rec["id"] in hard_ids
        rows.append(rec)
    rows.sort(key=lambda r: r["id"])
    assert len({r["id"] for r in rows}) == len(rows), "duplicate instance ids"
    assert hard_ids <= {r["id"] for r in rows}, "hardEN ids outside the pool"

    dev_docs = choose_dev_docs(rows)
    input_fields = ["id", "source", "doc", "lemma", "pos", "tokens", "target_index", "candidates"]
    dev = [{**{k: r[k] for k in input_fields}, "gold": r["gold"], "hard": r["hard"]} for r in rows if r["doc"] in dev_docs]
    test_rows = [r for r in rows if r["doc"] not in dev_docs]
    test_inputs = [{k: r[k] for k in input_fields} for r in test_rows]
    key = {
        "description": "Hidden answer key for the WSD test split. Built by eval/test/build_split.py.",
        "dev_ids": [r["id"] for r in dev],
        "instances": {
            r["id"]: {
                "gold": r["gold"],
                "candidates": r["candidates"],
                "pos": r["pos"],
                "source": r["source"],
                "hard": r["hard"],
            }
            for r in test_rows
        },
    }
    write_jsonl(args.data_out / "dev.jsonl", dev)
    write_jsonl(args.data_out / "test.jsonl", test_inputs)
    args.key_out.parent.mkdir(parents=True, exist_ok=True)
    args.key_out.write_text(json.dumps(key, indent=0, sort_keys=True) + "\n")

    def stats(part):
        c = Counter(r["source"] for r in part)
        return dict(sorted(c.items())), sum(1 for r in part if r["hard"]), len(part)

    print("[build_split] dev  ", stats([r for r in rows if r["doc"] in dev_docs]), file=sys.stderr)
    print("[build_split] test ", stats(test_rows), file=sys.stderr)
    print("[build_split] dev docs", sorted(dev_docs), file=sys.stderr)


if __name__ == "__main__":
    main()
