from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import nltk
from nltk.corpus import wordnet as wn


POS = ["n", "v", "a", "r"]


def pos_bucket(pos: str) -> str:
    return "a" if pos == "s" else pos


def candidate_synsets(lemma: str, pos: str):
    return [s for s in wn.synsets(lemma, pos=pos) if pos_bucket(s.pos()) == pos]


def ensure_nltk(data_dir: Path) -> None:
    nltk.data.path.insert(0, str(data_dir))
    for resource in ["corpora/wordnet", "corpora/omw-1.4"]:
        nltk.data.find(resource)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip()


def mark_target(sentence: str, lemma: str) -> str:
    pattern = re.compile(rf"\b({re.escape(lemma.replace('_', ' '))}|{re.escape(lemma)})\b", re.I)
    marked, n = pattern.subn(r"[D] \1 [D]", sentence, count=1)
    if n:
        return marked
    return f"[D] {lemma.replace('_', ' ')} [D] :: {sentence}"


def related_synsets(synset):
    rels = []
    for attr in [
        "hypernyms",
        "hyponyms",
        "instance_hypernyms",
        "instance_hyponyms",
        "member_holonyms",
        "part_holonyms",
        "substance_holonyms",
        "member_meronyms",
        "part_meronyms",
        "substance_meronyms",
        "also_sees",
        "similar_tos",
        "attributes",
        "entailments",
        "causes",
        "verb_groups",
    ]:
        if hasattr(synset, attr):
            rels.extend(getattr(synset, attr)())
    return rels


def gloss(synset_name: str, include_examples: bool = False) -> str:
    synset = wn.synset(synset_name)
    parts = [normalize(synset.definition())]
    # Evaluation contexts are generated from WordNet examples, so examples are
    # excluded by default to avoid leaking the answer through candidate text.
    examples = [normalize(x) for x in synset.examples()[:2]] if include_examples else []
    if examples:
        parts.append("Examples: " + " ".join(examples))
    lemmas = ", ".join(l.name().replace("_", " ") for l in synset.lemmas()[:5])
    if lemmas:
        parts.append("Synonyms: " + lemmas)
    return " ".join(parts)


def build_neighborhoods(lemma: str, pos: str, max_neighbors: int = 8) -> dict[str, list[str]]:
    candidates = candidate_synsets(lemma, pos)
    raw = {}
    for syn in candidates:
        nodes = [syn] + related_synsets(syn)
        seen = []
        for node in nodes:
            if pos_bucket(node.pos()) == pos and node.name() not in seen:
                seen.append(node.name())
            if len(seen) >= max_neighbors:
                break
        raw[syn.name()] = seen or [syn.name()]

    owners = defaultdict(set)
    for cand, nodes in raw.items():
        for node in nodes:
            owners[node].add(cand)

    separated = {}
    for cand, nodes in raw.items():
        kept = [node for node in nodes if len(owners[node]) == 1]
        if cand not in kept:
            kept.insert(0, cand)
        separated[cand] = kept[:max_neighbors]
    return separated


def make_records(seed: int, max_per_pos: int, min_senses: int = 2):
    rng = random.Random(seed)
    records = []
    for pos in POS:
        by_lemma = defaultdict(list)
        for syn in wn.all_synsets(pos=pos):
            if not syn.examples():
                continue
            for lemma_obj in syn.lemmas():
                lemma = lemma_obj.name().lower()
                if len(candidate_synsets(lemma, pos)) >= min_senses:
                    by_lemma[lemma].append(syn)
        lemmas = list(by_lemma)
        rng.shuffle(lemmas)
        count = 0
        for lemma in lemmas:
            usable = [s for s in dict.fromkeys(by_lemma[lemma]) if s.examples() and pos_bucket(s.pos()) == pos]
            if len({s.name() for s in usable}) < 2:
                continue
            for syn in usable[:2]:
                sent = normalize(rng.choice(syn.examples()))
                records.append(
                    {
                        "id": f"{lemma}.{pos}.{len(records)}",
                        "lemma": lemma,
                        "pos": pos,
                        "sentence": mark_target(sent, lemma),
                        "gold": syn.name(),
                        "candidates": [s.name() for s in candidate_synsets(lemma, pos)],
                        "neighborhoods": build_neighborhoods(lemma, pos),
                    }
                )
            count += 1
            if count >= max_per_pos:
                break
    rng.shuffle(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--nltk-data", type=Path, default=Path("data/downloads/nltk_data"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-per-pos", type=int, default=180)
    args = parser.parse_args()

    ensure_nltk(args.nltk_data)
    records = make_records(args.seed, args.max_per_pos)
    split = int(len(records) * 0.75)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train.jsonl").write_text("\n".join(json.dumps(x) for x in records[:split]) + "\n")
    (args.out / "eval.jsonl").write_text("\n".join(json.dumps(x) for x in records[split:]) + "\n")
    meta = {"records": len(records), "train": split, "eval": len(records) - split, "seed": args.seed}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
