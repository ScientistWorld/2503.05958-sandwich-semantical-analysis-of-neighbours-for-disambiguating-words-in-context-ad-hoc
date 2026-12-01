"""Turn one or more score dumps (dump_scores.py) into a prediction file.

modes
  argmax      - the method's own rule: top-K (30) by coarse score, then the
                highest class score (reproduces method/sandwich.py predictions)
  ensemble    - same rule on coarse/class scores averaged over all dumps
  seen        - argmax restricted to the lemma's training-labelled senses
                (paired) / excluding them (random)
  match       - one-to-one assignment of distinct senses across the eval rows
                of the same lemma, maximising summed class score
  seen_match  - seen + match
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

TOP_K = 30


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def average(dumps: list[list[dict]]) -> list[dict]:
    by_id = [{r["id"]: r for r in d} for d in dumps]
    rows = []
    for r in dumps[0]:
        coarse = {c: sum(b[r["id"]]["coarse"][c] for b in by_id) / len(by_id) for c in r["candidates"]}
        klass = {c: sum(b[r["id"]]["class"][c] for b in by_id) / len(by_id) for c in r["candidates"]}
        rows.append({**r, "coarse": coarse, "class": klass})
    return rows


def topk(row) -> list[str]:
    ranked = [c for _, c in sorted(zip([row["coarse"][c] for c in row["candidates"]], row["candidates"]), reverse=True)]
    return ranked[: min(TOP_K, len(ranked))]


def argmax(options, scores):
    return max(((c, scores[c]) for c in options), key=lambda kv: kv[1])[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dumps", nargs="+", required=True)
    p.add_argument("--mode", default="argmax")
    p.add_argument("--train", type=Path, default=None)
    p.add_argument("--split", choices=["paired", "random"], default="paired")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    dumps = [read_jsonl(d) for d in args.dumps]
    rows = average(dumps) if len(dumps) > 1 else dumps[0]
    seen = defaultdict(set)
    if args.train:
        for r in read_jsonl(args.train):
            seen[(r["lemma"], r["pos"])].add(r["gold"])

    def options(row):
        opts = topk(row)
        if "seen" in args.mode:
            s = seen[(row["lemma"], row["pos"])]
            keep = [c for c in opts if (c in s) == (args.split == "paired")]
            opts = keep or opts
        return opts

    pred = {}
    if "match" in args.mode:
        groups = defaultdict(list)
        for r in rows:
            groups[(r["lemma"], r["pos"])].append(r)
        for group in groups.values():
            opts = [options(r) for r in group]
            common = [c for c in opts[0] if all(c in o for o in opts[1:])]
            if len(group) == 1 or len(common) < len(group):
                for r, o in zip(group, opts):
                    pred[r["id"]] = argmax(o, r["class"])
                continue
            best, best_val = None, float("-inf")
            for combo in permutations(common, len(group)):
                val = sum(r["class"][c] for r, c in zip(group, combo))
                if val > best_val:
                    best, best_val = combo, val
            for r, c in zip(group, best):
                pred[r["id"]] = c
    else:
        for r in rows:
            pred[r["id"]] = argmax(options(r), r["class"])

    out = [{
        "id": r["id"], "lemma": r["lemma"], "pos": r["pos"], "gold": r["gold"],
        "prediction": pred[r["id"]], "correct": pred[r["id"]] == r["gold"],
        "num_candidates": len(r["candidates"]),
    } for r in rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in out) + "\n")
    acc = 100.0 * sum(r["correct"] for r in out) / len(out)
    print(f"[decode] {args.mode} over {len(dumps)} dump(s): full-eval accuracy {acc:.2f} -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
