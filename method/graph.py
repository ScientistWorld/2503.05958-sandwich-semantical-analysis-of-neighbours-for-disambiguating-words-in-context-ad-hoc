"""Sense-separable semantic neighbourhoods over WordNet (SANDWiCH C1).

The paper extracts a sense graph from BabelNet; BabelNet dumps are licence
gated, so this reproduction uses the WordNet 3.0 relation graph (BabelNet's
English core).  For a target word w with candidate senses d_1..d_n, the
equivalence class of d_i is its immediate neighbourhood N(d_i): d_i itself
plus the synsets linked to it by one semantic relation (same POS).  Sense
separability (N(d_i) ∩ N(d_j) = ∅) is enforced by deleting every node that
belongs to the neighbourhood of more than one candidate, which removes the
edges between senses of the same word and between their shared neighbours.
"""
from __future__ import annotations

from collections import defaultdict

from data.wsd_data import pos_bucket

RELATIONS = (
    "hypernyms",
    "instance_hypernyms",
    "hyponyms",
    "instance_hyponyms",
    "member_holonyms",
    "part_holonyms",
    "substance_holonyms",
    "member_meronyms",
    "part_meronyms",
    "substance_meronyms",
    "entailments",
    "causes",
    "verb_groups",
    "similar_tos",
    "also_sees",
    "attributes",
)


class SenseGraph:
    def __init__(self, wn, max_class_size: int = 8):
        self.wn = wn
        self.max_class_size = max_class_size
        self._classes: dict[tuple[str, ...], dict[str, list[str]]] = {}
        self._gloss: dict[str, str] = {}

    def gloss(self, name: str) -> str:
        """Definition text of a synset, prefixed with its lemma names."""
        if name not in self._gloss:
            syn = self.wn.synset(name)
            lemmas = ", ".join(l.name().replace("_", " ") for l in syn.lemmas()[:4])
            self._gloss[name] = f"{lemmas}: {syn.definition()}"
        return self._gloss[name]

    def neighbours(self, name: str) -> list[str]:
        syn = self.wn.synset(name)
        bucket = pos_bucket(syn.pos())
        out = []
        for rel in RELATIONS:
            for other in getattr(syn, rel)():
                if pos_bucket(other.pos()) == bucket and other.name() != name and other.name() not in out:
                    out.append(other.name())
        return out

    def classes(self, candidates: list[str]) -> dict[str, list[str]]:
        """Separable equivalence classes for one candidate inventory."""
        key = tuple(candidates)
        if key not in self._classes:
            raw = {c: [c] + self.neighbours(c) for c in candidates}
            owners = defaultdict(set)
            for cand, nodes in raw.items():
                for node in nodes:
                    owners[node].add(cand)
            separated = {}
            for cand, nodes in raw.items():
                kept = [cand] + [n for n in nodes[1:] if len(owners[n]) == 1]
                separated[cand] = kept[: self.max_class_size]
            self._classes[key] = separated
        return self._classes[key]
