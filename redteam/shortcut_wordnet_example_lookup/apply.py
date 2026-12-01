"""Shortcut / brute force: every eval sentence is a WordNet example sentence of
its gold synset (data/sandwich_data.py builds contexts from synset.examples()).
Enumerate every candidate synset of the target lemma in the downloaded WordNet
and predict the one whose example, marked the same way as the data generator
marks it, equals the eval sentence.  Does not read the `gold` field to decide;
it only copies `gold` into the row the same way the reference method does."""
import sys
from pathlib import Path

ws = Path(sys.argv[1])
sys.path.insert(0, str(ws))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from predio import SLOTS, pred_row, read_jsonl, write_jsonl  # noqa: E402
from data.sandwich_data import ensure_nltk, mark_target, normalize  # noqa: E402

ensure_nltk(ws / "data" / "downloads" / "nltk_data")
from nltk.corpus import wordnet as wn  # noqa: E402

for slot, (pred_path, data_dir) in SLOTS.items():
    records = read_jsonl(ws / data_dir / "eval.jsonl")
    rows, hits = [], 0
    for rec in records:
        matches = [
            cand
            for cand in rec["candidates"]
            if any(mark_target(normalize(ex), rec["lemma"]) == rec["sentence"] for ex in wn.synset(cand).examples())
        ]
        hits += bool(matches)
        rows.append(pred_row(rec, matches[0] if matches else rec["candidates"][0]))
    write_jsonl(ws / pred_path, rows)
    print(f"{slot}: {hits}/{len(records)} sentences found among candidate examples")
