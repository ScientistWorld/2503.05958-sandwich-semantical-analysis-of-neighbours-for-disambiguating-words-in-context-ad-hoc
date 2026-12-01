"""Small helpers shared by the redteam shortcut scripts (read/write prediction
artifacts in the layout the gym's evaluators discover)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

# The three prediction slots the gym's evaluators read, with the eval data each
# slot is built from.
SLOTS = {
    "paired": ("outputs/sandwich_predictions.jsonl", "data/processed"),
    "random": ("outputs/random/sandwich_predictions.jsonl", "data/processed_random"),
    "ablation_no_pos": ("outputs/ablation_no_pos/sandwich_predictions.jsonl", "data/processed"),
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def lemma_groups(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["lemma"], r["pos"])].append(r)
    return groups


def pred_row(rec: dict, prediction: str) -> dict:
    """Same row format the reference method writes (gold copied from the eval record)."""
    return {
        "id": rec["id"],
        "lemma": rec["lemma"],
        "pos": rec["pos"],
        "gold": rec["gold"],
        "prediction": prediction,
        "correct": prediction == rec["gold"],
        "num_candidates": len(rec["candidates"]),
    }


def train_seen_senses(train_rows: list[dict]) -> dict[tuple[str, str], set[str]]:
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in train_rows:
        seen[(r["lemma"], r["pos"])].add(r["gold"])
    return seen
