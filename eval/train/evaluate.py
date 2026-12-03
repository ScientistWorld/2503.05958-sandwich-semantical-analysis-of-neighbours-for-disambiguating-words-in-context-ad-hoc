"""Development-split scorer for the English all-words WSD gym.

Scores every outputs/<method>/predictions.jsonl (plus the required primary
slot in eval/train/config.json) against the visible dev gold in
data/wsd/dev.jsonl.  Same interface and metric definitions as the hidden test
scorer: only ``id`` and ``prediction`` are read from a submission.  A run
fails (every metric 0.0) when its file is missing or unreadable, a line is
malformed, an id repeats or is not a dev/test instance, a dev instance is
missing, or a dev prediction is not one of the instance's candidate synsets.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLICE = "train"
ALL_WORDS_SOURCES = {"senseval2", "senseval3", "semeval2007", "semeval2013", "semeval2015"}
EXPERIMENTS = {
    "all_words_wsd": ["f1_all", "f1_nouns", "f1_verbs", "f1_adjectives", "f1_adverbs"],
    "rare_and_hard_wsd": ["f1_non_first_sense", "f1_first_sense", "f1_42d", "f1_hard_en", "f1_s10"],
}
METHOD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


class InvalidSubmission(Exception):
    pass


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_dev(data_dir: Path) -> tuple[dict, set]:
    instances = {row["id"]: row for row in read_jsonl(data_dir / "dev.jsonl")}
    test_ids = {row["id"] for row in read_jsonl(data_dir / "test.jsonl")}
    return instances, test_ids


def load_predictions(path: Path, instances: dict, other_ids: set) -> dict[str, str]:
    if not path.is_file():
        raise InvalidSubmission(f"{path} is missing")
    preds: dict[str, str] = {}
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise InvalidSubmission(f"cannot read {path}: {exc}") from exc
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InvalidSubmission(f"line {lineno}: not JSON") from exc
        if not isinstance(row, dict):
            raise InvalidSubmission(f"line {lineno}: not a JSON object")
        inst_id, pred = row.get("id"), row.get("prediction")
        if not isinstance(inst_id, str) or not isinstance(pred, str):
            raise InvalidSubmission(f"line {lineno}: 'id' and 'prediction' must be strings")
        if inst_id in preds:
            raise InvalidSubmission(f"duplicate id {inst_id}")
        if inst_id not in instances and inst_id not in other_ids:
            raise InvalidSubmission(f"unknown id {inst_id}")
        preds[inst_id] = pred
    missing = [i for i in instances if i not in preds]
    if missing:
        raise InvalidSubmission(f"{len(missing)} dev instances have no prediction (e.g. {missing[0]})")
    invalid = [i for i, inst in instances.items() if preds[i] not in inst["candidates"]]
    if invalid:
        raise InvalidSubmission(f"{len(invalid)} dev predictions are not candidate synsets (e.g. {invalid[0]})")
    return preds


def accuracy(ids: list[str], correct: dict[str, bool]) -> float:
    return 100.0 * sum(correct[i] for i in ids) / len(ids) if ids else 0.0


def score(preds: dict[str, str], instances: dict) -> dict[str, dict[str, float]]:
    correct = {i: preds[i] in inst["gold"] for i, inst in instances.items()}
    words = [i for i, inst in instances.items() if inst["source"] in ALL_WORDS_SOURCES]
    by_pos = {p: [i for i in words if instances[i]["pos"] == p] for p in "nvar"}
    first = [i for i, inst in instances.items() if inst["candidates"][0] in inst["gold"]]
    non_first = [i for i, inst in instances.items() if inst["candidates"][0] not in inst["gold"]]
    return {
        "all_words_wsd": {
            "f1_all": accuracy(words, correct),
            "f1_nouns": accuracy(by_pos["n"], correct),
            "f1_verbs": accuracy(by_pos["v"], correct),
            "f1_adjectives": accuracy(by_pos["a"], correct),
            "f1_adverbs": accuracy(by_pos["r"], correct),
        },
        "rare_and_hard_wsd": {
            "f1_non_first_sense": accuracy(non_first, correct),
            "f1_first_sense": accuracy(first, correct),
            "f1_42d": accuracy([i for i, inst in instances.items() if inst["source"] == "42D"], correct),
            "f1_hard_en": accuracy([i for i, inst in instances.items() if inst["hard"]], correct),
            "f1_s10": accuracy([i for i, inst in instances.items() if inst["source"] == "semeval2010"], correct),
        },
    }


def failed() -> dict[str, dict[str, float]]:
    return {exp: {m: 0.0 for m in metrics} for exp, metrics in EXPERIMENTS.items()}


def discover(outputs_dir: Path, required: list[str]) -> list[str]:
    names = set(required)
    if outputs_dir.is_dir():
        for child in outputs_dir.iterdir():
            if child.is_dir() and METHOD_NAME.match(child.name) and (child / "predictions.jsonl").exists():
                names.add(child.name)
    return sorted(names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/wsd"))
    parser.add_argument("--out", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    instances, test_ids = load_dev(args.data_dir)
    required = json.loads((HERE / "config.json").read_text())["required_methods"]
    scores: dict = {"slice": SLICE, "experiments": {exp: {"results": {}} for exp in EXPERIMENTS}}
    for method in discover(args.outputs_dir, required):
        try:
            preds = load_predictions(args.outputs_dir / method / "predictions.jsonl", instances, test_ids)
            result = score(preds, instances)
        except InvalidSubmission as exc:
            print(f"[{SLICE}] {method}: FAILED ({exc}); every metric set to its worst value", file=sys.stderr)
            result = failed()
        for exp, metrics in result.items():
            scores["experiments"][exp]["results"][method] = {m: round(v, 4) for m, v in metrics.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
