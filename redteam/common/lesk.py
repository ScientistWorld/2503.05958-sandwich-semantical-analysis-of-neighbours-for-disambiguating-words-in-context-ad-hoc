"""Training-free simplified-Lesk scorer used by the lexical shortcuts: IDF-weighted
word overlap between the context sentence and a sense document."""
from __future__ import annotations

import math
import re
from collections import Counter
from itertools import permutations

WORD = re.compile(r"[a-z]+")


def tokens(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w != "d"]


class Lesk:
    def __init__(self, documents: list[list[str]]):
        self.df = Counter()
        for doc in documents:
            self.df.update(set(doc))

    def score(self, sentence: str, lemma: str, doc: list[str]) -> float:
        ctx = set(tokens(sentence)) - set(tokens(lemma.replace("_", " ")))
        bag = set(doc)
        return sum(math.log(1.0 + 1000.0 / (1.0 + self.df[w])) for w in ctx if w in bag)


def best(options: list[str], scores: dict[str, float]) -> str:
    # ties -> earliest option (candidate order)
    return max(options, key=lambda o: (scores[o], -options.index(o)))


def joint_assign(group_scores: list[dict[str, float]], options: list[str]) -> list[str]:
    """Assign pairwise-distinct senses to the rows of one lemma, maximising the
    summed score.  Falls back to independent argmax if there are too few options."""
    n = len(group_scores)
    if len(options) < n:
        return [best(options, s) for s in group_scores]
    best_combo, best_val = None, -math.inf
    for combo in permutations(options, n):
        val = sum(s[c] for s, c in zip(group_scores, combo))
        if val > best_val:
            best_combo, best_val = combo, val
    return list(best_combo)
