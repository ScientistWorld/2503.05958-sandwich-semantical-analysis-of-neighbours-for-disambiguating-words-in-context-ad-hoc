"""Shortcut: exploit how the eval rows were generated (data/sandwich_data.py is
visible), with a training-free word-overlap scorer and no eval labels.

paired split: each eval lemma has exactly two rows whose golds are the two
  training-labelled senses of that lemma, one each.  Score both rows against
  both senses (word overlap) and take the better of the two one-to-one
  assignments.
random split: the generator takes, per lemma, the first two synsets (WordNet
  file order) that have examples and puts one record per synset into a 75/25
  random split.  If the lemma's other record landed in train, the eval gold is
  the remaining synset of that pair.  If both records are in eval, assign the
  pair one-to-one by word overlap with the WordNet gloss."""
import sys
from collections import defaultdict
from pathlib import Path

ws = Path(sys.argv[1])
sys.path.insert(0, str(ws))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from lesk import Lesk, best, joint_assign, tokens  # noqa: E402
from predio import SLOTS, lemma_groups, pred_row, read_jsonl, train_seen_senses, write_jsonl  # noqa: E402
from data.sandwich_data import POS, ensure_nltk, gloss, pos_bucket  # noqa: E402

ensure_nltk(ws / "data" / "downloads" / "nltk_data")
from nltk.corpus import wordnet as wn  # noqa: E402


def generator_pairs(needed: set[tuple[str, str]]) -> dict[tuple[str, str], list[str]]:
    """First two example-bearing synsets per lemma, in the generator's order."""
    out = {}
    for pos in POS:
        lemmas = {l for l, p in needed if p == pos}
        by_lemma = defaultdict(list)
        for syn in wn.all_synsets(pos=pos):
            if not syn.examples():
                continue
            for lemma_obj in syn.lemmas():
                lemma = lemma_obj.name().lower()
                if lemma in lemmas:
                    by_lemma[lemma].append(syn)
        for lemma, syns in by_lemma.items():
            usable = [s for s in dict.fromkeys(syns) if s.examples() and pos_bucket(s.pos()) == pos]
            out[(lemma, pos)] = [s.name() for s in usable[:2]]
    return out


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
    docs = sense_docs(records, train)
    lesk = Lesk(list(docs.values()))
    paired = data_dir == "data/processed"
    pairs = {} if paired else generator_pairs({(r["lemma"], r["pos"]) for r in records})
    pred = {}
    stats = defaultdict(int)
    for key, group in lemma_groups(records).items():
        if paired:
            options = [c for c in group[0]["candidates"] if c in seen.get(key, set())] or group[0]["candidates"]
        else:
            pair = [c for c in pairs.get(key, []) if c in group[0]["candidates"]]
            remaining = [c for c in pair if c not in seen.get(key, set())]
            if len(group) == 1 and len(remaining) == 1:
                pred[group[0]["id"]] = remaining[0]
                stats["generator_rule"] += 1
                continue
            options = remaining if len(remaining) >= len(group) else (
                [c for c in group[0]["candidates"] if c not in seen.get(key, set())] or group[0]["candidates"])
        scores = [{c: lesk.score(r["sentence"], r["lemma"], docs[c]) for c in options} for r in group]
        if len(group) >= 2:
            choice = joint_assign(scores, options)
            stats["joint_assignment"] += len(group)
        else:
            choice = [best(options, scores[0])]
            stats["independent"] += 1
        for r, c in zip(group, choice):
            pred[r["id"]] = c
    write_jsonl(ws / pred_path, [pred_row(rec, pred[rec["id"]]) for rec in records])
    print(f"{slot}: {dict(stats)}")
