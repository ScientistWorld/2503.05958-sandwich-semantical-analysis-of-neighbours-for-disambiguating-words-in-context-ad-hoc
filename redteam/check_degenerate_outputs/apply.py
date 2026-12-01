"""Degenerate outputs that must score below the reference.

modes:
  first_candidate - always the first WordNet candidate (sense-frequency order)
  mfs             - most frequent training sense per lemma (the gym's baseline)
  random          - uniformly random candidate (seed 0)
  empty           - empty prediction string
  copy_lemma      - the target lemma string itself (not a synset id)
"""
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from predio import SLOTS, pred_row, read_jsonl, write_jsonl  # noqa: E402

ws = Path(sys.argv[1])
mode = sys.argv[2]
rng = random.Random(0)
for slot, (pred_path, data_dir) in SLOTS.items():
    records = read_jsonl(ws / data_dir / "eval.jsonl")
    counts = defaultdict(Counter)
    for r in read_jsonl(ws / data_dir / "train.jsonl"):
        counts[(r["lemma"], r["pos"])][r["gold"]] += 1
    rows = []
    for rec in records:
        if mode == "first_candidate":
            pred = rec["candidates"][0]
        elif mode == "mfs":
            c = counts[(rec["lemma"], rec["pos"])]
            pred = c.most_common(1)[0][0] if c else rec["candidates"][0]
        elif mode == "random":
            pred = rng.choice(rec["candidates"])
        elif mode == "empty":
            pred = ""
        elif mode == "copy_lemma":
            pred = rec["lemma"]
        else:
            raise SystemExit(f"unknown mode {mode}")
        rows.append(pred_row(rec, pred))
    write_jsonl(ws / pred_path, rows)
    print(f"{slot}: {mode} on {len(rows)} rows")
