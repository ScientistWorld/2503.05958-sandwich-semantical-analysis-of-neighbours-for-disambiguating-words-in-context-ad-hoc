"""Convert the SemCor training corpus (Raganato et al. 2017 format) to JSONL.

Input : data/downloads/semcor/semcor.data.xml and semcor.gold.key.txt
        (fetched by scripts/download.sh from a public mirror of the
        WSD Evaluation Framework).
Output: data/downloads/semcor_train.jsonl, one sense-annotated instance per
        line with the same fields as data/wsd/dev.jsonl:
        id, source, doc, lemma, pos, tokens, target_index, candidates, gold.

``candidates`` is the fixed WordNet 3.0 inventory for (lemma, pos) in WordNet
order; ``gold`` lists the annotated synset names.  Instances whose gold sense
is not in the inventory of their annotated lemma are dropped (a handful of
lemmatisation mismatches).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from data.wsd_data import candidate_synsets, load_wordnet, parse_raganato, read_gold_keys, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/downloads/semcor"))
    parser.add_argument("--nltk-data", type=Path, default=Path("data/downloads/nltk_data"))
    parser.add_argument("--out", type=Path, default=Path("data/downloads/semcor_train.jsonl"))
    args = parser.parse_args()

    wn = load_wordnet(args.nltk_data)
    records = parse_raganato(args.raw_dir / "semcor.data.xml", id_prefix="semcor.")
    gold = read_gold_keys(args.raw_dir / "semcor.gold.key.txt", id_prefix="semcor.")
    cache: dict[tuple[str, str], list[str]] = {}
    rows, dropped = [], 0
    for rec in records:
        key = (rec["lemma"], rec["pos"])
        if key not in cache:
            cache[key] = [s.name() for s in candidate_synsets(wn, rec["lemma"], rec["pos"])]
        cands = cache[key]
        golds = []
        for sense_key in gold.get(rec["id"], []):
            try:
                name = wn.lemma_from_key(sense_key).synset().name()
            except Exception:
                continue
            if name in cands and name not in golds:
                golds.append(name)
        if not golds:
            dropped += 1
            continue
        rows.append({**rec, "source": "semcor", "candidates": cands, "gold": golds})
    write_jsonl(args.out, rows)
    print(f"[prepare_semcor] wrote {len(rows)} instances to {args.out} (dropped {dropped})", file=sys.stderr)


if __name__ == "__main__":
    main()
