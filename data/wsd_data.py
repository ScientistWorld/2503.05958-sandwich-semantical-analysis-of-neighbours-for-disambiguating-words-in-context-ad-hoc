"""Shared, method-agnostic helpers for the English all-words WSD data.

Nothing here knows any answer for the hidden test split.  The helpers
parse the Raganato et al. (2017) XML format, load WordNet 3.0 through NLTK
from the workspace copy in ``data/downloads/nltk_data`` and build the fixed
candidate inventory (all WordNet synsets of the target lemma for its part of
speech, in WordNet order).
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

UPOS_TO_WN = {"NOUN": "n", "VERB": "v", "ADJ": "a", "ADV": "r"}
DEFAULT_NLTK_DATA = Path("data/downloads/nltk_data")

_WN = None


def load_wordnet(nltk_data: Path | str = DEFAULT_NLTK_DATA):
    """Return the NLTK WordNet 3.0 reader rooted at the workspace copy."""
    global _WN
    if _WN is None:
        import nltk

        nltk.data.path.insert(0, str(Path(nltk_data).resolve()))
        from nltk.corpus import wordnet as wn

        wn.ensure_loaded()
        _WN = wn
    return _WN


def pos_bucket(pos: str) -> str:
    return "a" if pos == "s" else pos


def candidate_synsets(wn, lemma: str, pos: str) -> list:
    """All WordNet synsets of ``lemma`` with part of speech ``pos`` (n/v/a/r).

    Adjective satellites (``s``) belong to the adjective bucket.  The order is
    WordNet's own sense order.
    """
    out = []
    for syn in wn.synsets(lemma, pos=pos):
        if pos_bucket(syn.pos()) == pos and syn not in out:
            out.append(syn)
    return out


def parse_raganato(xml_path: Path | str, id_prefix: str = "") -> list[dict]:
    """Parse a Raganato-format ``*.data.xml`` into one record per instance.

    Each record has ``id``, ``doc``, ``lemma``, ``pos`` (n/v/a/r), ``tokens``
    (surface forms of the whole sentence) and ``target_index``.
    """
    root = ET.parse(str(xml_path)).getroot()
    records = []
    for sentence in root.iter("sentence"):
        elements = [el for el in sentence if el.tag in {"wf", "instance"}]
        tokens = [(el.text or "").strip() for el in elements]
        for idx, el in enumerate(elements):
            if el.tag != "instance":
                continue
            pos = UPOS_TO_WN.get(el.get("pos", ""))
            if pos is None:
                continue
            inst_id = id_prefix + el.get("id")
            records.append(
                {
                    "id": inst_id,
                    "doc": ".".join(inst_id.split(".")[:2]),
                    "lemma": el.get("lemma"),
                    "pos": pos,
                    "tokens": tokens,
                    "target_index": idx,
                }
            )
    return records


def read_gold_keys(path: Path | str, id_prefix: str = "") -> dict[str, list[str]]:
    gold = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if parts:
            gold[id_prefix + parts[0]] = parts[1:]
    return gold


def read_jsonl(path: Path | str) -> list[dict]:
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path | str, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
