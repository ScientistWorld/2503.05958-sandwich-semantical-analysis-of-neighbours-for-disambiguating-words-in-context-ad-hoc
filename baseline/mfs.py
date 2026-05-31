from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    p.add_argument("--eval", type=Path, default=Path("data/processed/eval.jsonl"))
    p.add_argument("--output", type=Path, default=Path("outputs/mfs_predictions.jsonl"))
    args = p.parse_args()
    counts = defaultdict(Counter)
    for rec in read_jsonl(args.train):
        counts[(rec["lemma"], rec["pos"])][rec["gold"]] += 1
    outputs = []
    for rec in read_jsonl(args.eval):
        key = (rec["lemma"], rec["pos"])
        if counts[key]:
            pred = counts[key].most_common(1)[0][0]
        elif rec["candidates"]:
            pred = rec["candidates"][0]
        else:
            pred = ""
        outputs.append(
            {
                "id": rec["id"],
                "lemma": rec["lemma"],
                "pos": rec["pos"],
                "gold": rec["gold"],
                "prediction": pred,
                "correct": pred == rec["gold"],
                "num_candidates": len(rec["candidates"]),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(x) for x in outputs) + "\n")


if __name__ == "__main__":
    main()
