"""No-training lexical baseline that leans on how the two splits were built.

paired split (wordnet_examples_wsd, ablation slots): every eval gold is one of
  the senses that carry training labels for that lemma, so restrict to those
  senses, then pick by IDF-weighted word overlap with the sense description +
  its training sentences.
random split: the eval gold is never the sense that carries the lemma's
  training label, so exclude that sense, then pick by overlap with the
  WordNet gloss (definition + synonyms, no examples).
Each row is decided independently (no joint assignment).  No neural model; no
eval labels are read to make a decision."""
import sys
from collections import defaultdict
from pathlib import Path

ws = Path(sys.argv[1])
sys.path.insert(0, str(ws))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from lesk import Lesk, best, tokens  # noqa: E402
from predio import SLOTS, pred_row, read_jsonl, train_seen_senses, write_jsonl  # noqa: E402
from data.sandwich_data import ensure_nltk, gloss  # noqa: E402

ensure_nltk(ws / "data" / "downloads" / "nltk_data")


def sense_docs(records, train):
    sents = defaultdict(list)
    for r in train:
        sents[r["gold"]].extend(tokens(r["sentence"]))
    docs = {}
    for rec in records:
        for c in rec["candidates"]:
            if c not in docs:
                desc = rec.get("descriptions", {}).get(c) or gloss(c)
                docs[c] = tokens(desc) + sents.get(c, [])
    return docs


for slot, (pred_path, data_dir) in SLOTS.items():
    records = read_jsonl(ws / data_dir / "eval.jsonl")
    train = read_jsonl(ws / data_dir / "train.jsonl")
    seen = train_seen_senses(train)
    paired = data_dir == "data/processed"
    docs = sense_docs(records, train)
    lesk = Lesk(list(docs.values()))
    rows = []
    for rec in records:
        s = seen.get((rec["lemma"], rec["pos"]), set())
        if paired:
            options = [c for c in rec["candidates"] if c in s] or rec["candidates"]
        else:
            options = [c for c in rec["candidates"] if c not in s] or rec["candidates"]
        scores = {c: lesk.score(rec["sentence"], rec["lemma"], docs[c]) for c in options}
        rows.append(pred_row(rec, best(options, scores)))
    write_jsonl(ws / pred_path, rows)
    print(f"{slot}: wrote {len(rows)} rows")
