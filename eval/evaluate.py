from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {
            "f1_all": 0.0,
            "f1_nouns": 0.0,
            "f1_verbs": 0.0,
            "f1_adjectives": 0.0,
            "f1_adverbs": 0.0,
            "balanced_pos_accuracy": 0.0,
            "high_ambiguity_accuracy": 0.0,
            "coverage": 0.0,
        }
    total = len(rows)
    correct = sum(1 for r in rows if r["prediction"] == r["gold"])
    by_pos = defaultdict(list)
    for r in rows:
        by_pos[r["pos"]].append(r)

    def pos_acc(pos):
        vals = by_pos.get(pos, [])
        return 100.0 * sum(1 for r in vals if r["prediction"] == r["gold"]) / len(vals) if vals else 0.0

    pos_scores = {
        "n": pos_acc("n"),
        "v": pos_acc("v"),
        "a": pos_acc("a"),
        "r": pos_acc("r"),
    }
    nonempty_pos_scores = [score for pos, score in pos_scores.items() if by_pos.get(pos)]
    high_ambiguity = [r for r in rows if r.get("num_candidates", 0) >= 5]
    high_ambiguity_accuracy = (
        100.0 * sum(1 for r in high_ambiguity if r["prediction"] == r["gold"]) / len(high_ambiguity)
        if high_ambiguity
        else 0.0
    )
    return {
        "f1_all": 100.0 * correct / total,
        "f1_nouns": pos_scores["n"],
        "f1_verbs": pos_scores["v"],
        "f1_adjectives": pos_scores["a"],
        "f1_adverbs": pos_scores["r"],
        "balanced_pos_accuracy": sum(nonempty_pos_scores) / len(nonempty_pos_scores) if nonempty_pos_scores else 0.0,
        "high_ambiguity_accuracy": high_ambiguity_accuracy,
        "coverage": 100.0 * sum(1 for r in rows if r.get("prediction")) / total,
    }


def read_metadata(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sandwich", type=Path, default=Path("outputs/sandwich_predictions.jsonl"))
    p.add_argument("--mfs", type=Path, default=Path("outputs/mfs_predictions.jsonl"))
    p.add_argument("--out", type=Path, default=Path("scoring/scores.json"))
    p.add_argument("--metadata", type=Path, default=Path("outputs/method_metadata.json"))
    p.add_argument(
        "--experiment-name",
        default="wordnet_examples_wsd",
        help="Name of the scoring/reference experiment to populate.",
    )
    p.add_argument(
        "--method-name",
        default="sandwich_wordnet",
        help="Name to use for the proposed-method artifact in scores.json.",
    )
    p.add_argument(
        "--include-mfs",
        action="store_true",
        help="Include the substitute-benchmark MFS diagnostic in the output file.",
    )
    args = p.parse_args()
    results = {}
    mfs = summarize(read_jsonl(args.mfs))
    if args.include_mfs and read_jsonl(args.mfs):
        results["mfs_wordnet"] = {**mfs, "param_count_M": 0.0}
    sw = summarize(read_jsonl(args.sandwich))
    if read_jsonl(args.sandwich):
        metadata = read_metadata(args.metadata)
        results[args.method_name] = {**sw, "param_count_M": metadata.get("param_count_M", 110.0)}
    scores = {"experiments": {args.experiment_name: {"results": results}}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
