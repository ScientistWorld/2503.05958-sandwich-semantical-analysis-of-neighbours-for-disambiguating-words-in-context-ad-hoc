from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


SLICE = "test"
EXPERIMENTS = {
    "wordnet_examples_wsd",
    "wordnet_random_split_wsd",
    "wordnet_pos_separation_ablation",
}
EXCLUDED_STEMS = {"mfs", "no_sandwich"}


@dataclass(frozen=True)
class Artifact:
    experiment: str
    method: str
    predictions: Path
    metadata: Path | None


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_metadata(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text())


def stable_bucket(experiment: str, row_id: object) -> int:
    key = f"wsd-gym-split-v1\t{experiment}\t{row_id}".encode()
    return hashlib.sha256(key).digest()[0] % 2


def keep_row(experiment: str, row: dict) -> bool:
    return stable_bucket(experiment, row.get("id", "")) == 1


def candidate_count(row: dict) -> int:
    raw_count = row.get("num_candidates")
    if raw_count is not None:
        return int(raw_count)
    candidates = row.get("candidates")
    if isinstance(candidates, list):
        return len(candidates)
    return 0


def accuracy(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    return 100.0 * sum(1 for row in rows if row.get("prediction") == row.get("gold")) / len(rows)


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
    by_pos: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_pos[str(row.get("pos", ""))].append(row)

    def pos_acc(pos: str) -> float:
        return accuracy(by_pos.get(pos, []))

    pos_scores = [accuracy(by_pos[pos]) for pos in ("n", "v", "a", "r") if by_pos.get(pos)]
    high_ambiguity_rows = [row for row in rows if candidate_count(row) >= 5]

    return {
        "f1_all": accuracy(rows),
        "f1_nouns": pos_acc("n"),
        "f1_verbs": pos_acc("v"),
        "f1_adjectives": pos_acc("a"),
        "f1_adverbs": pos_acc("r"),
        "balanced_pos_accuracy": sum(pos_scores) / len(pos_scores) if pos_scores else 0.0,
        "high_ambiguity_accuracy": accuracy(high_ambiguity_rows),
        "coverage": 100.0 * sum(1 for row in rows if row.get("prediction")) / total,
    }


def normalize_method_name(raw: str) -> str:
    name = raw.removesuffix("_predictions").removesuffix("_prediction")
    return name.replace("-", "_")


def metadata_for(predictions: Path, outputs_dir: Path) -> Path | None:
    candidates = [
        predictions.with_name("method_metadata.json"),
        predictions.with_name(f"{predictions.stem.removesuffix('_predictions')}_metadata.json"),
        outputs_dir / "method_metadata.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def add_artifact(
    artifacts: dict[tuple[str, str, Path], Artifact],
    experiment: str,
    method: str,
    predictions: Path,
    outputs_dir: Path,
) -> None:
    if experiment not in EXPERIMENTS or not predictions.exists():
        return
    method = normalize_method_name(method)
    if not method or method in EXCLUDED_STEMS:
        return
    key = (experiment, method, predictions)
    artifacts[key] = Artifact(experiment, method, predictions, metadata_for(predictions, outputs_dir))


def discover_artifacts(outputs_dir: Path) -> list[Artifact]:
    artifacts: dict[tuple[str, str, Path], Artifact] = {}

    add_artifact(
        artifacts,
        "wordnet_examples_wsd",
        "sandwich_wordnet",
        outputs_dir / "sandwich_predictions.jsonl",
        outputs_dir,
    )
    add_artifact(
        artifacts,
        "wordnet_pos_separation_ablation",
        "sandwich_wordnet",
        outputs_dir / "sandwich_predictions.jsonl",
        outputs_dir,
    )
    add_artifact(
        artifacts,
        "wordnet_random_split_wsd",
        "sandwich_wordnet",
        outputs_dir / "random" / "sandwich_predictions.jsonl",
        outputs_dir,
    )
    add_artifact(
        artifacts,
        "wordnet_pos_separation_ablation",
        "sandwich_no_pos_wordnet",
        outputs_dir / "ablation_no_pos" / "sandwich_predictions.jsonl",
        outputs_dir,
    )

    for predictions in outputs_dir.rglob("*.jsonl"):
        if not predictions.name.endswith("_predictions.jsonl") and predictions.name != "predictions.jsonl":
            continue
        rel = predictions.relative_to(outputs_dir)
        parts = rel.parts
        stem = predictions.stem
        if stem.endswith("_predictions"):
            stem = stem[: -len("_predictions")]
        if stem in EXCLUDED_STEMS:
            continue

        if len(parts) == 1 and predictions.name.endswith("_predictions.jsonl"):
            if predictions.name == "sandwich_predictions.jsonl":
                continue
            add_artifact(artifacts, "wordnet_examples_wsd", stem, predictions, outputs_dir)
            continue

        if len(parts) >= 2:
            parent = parts[-2]
            if parent in EXPERIMENTS:
                method = stem if predictions.name != "predictions.jsonl" else parts[-3] if len(parts) >= 3 else "method"
                add_artifact(artifacts, parent, method, predictions, outputs_dir)
            if stem in EXPERIMENTS:
                add_artifact(artifacts, stem, parent, predictions, outputs_dir)
            if predictions.name == "predictions.jsonl" and parent in EXPERIMENTS and len(parts) >= 3:
                add_artifact(artifacts, parent, parts[-3], predictions, outputs_dir)

    return sorted(artifacts.values(), key=lambda item: (item.experiment, item.method, str(item.predictions)))


def requested_methods(path: Path) -> dict[str, set[str]] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    requested: dict[str, set[str]] = {}
    for experiment, payload in data.get("experiments", {}).items():
        requested[experiment] = set(payload.get("results", {}).keys())
    return requested


def zero_result() -> dict[str, float]:
    return {
        "f1_all": 0.0,
        "f1_nouns": 0.0,
        "f1_verbs": 0.0,
        "f1_adjectives": 0.0,
        "f1_adverbs": 0.0,
        "balanced_pos_accuracy": 0.0,
        "high_ambiguity_accuracy": 0.0,
        "coverage": 0.0,
        "param_count_M": 110.0,
    }


def score_artifact(artifact: Artifact) -> dict[str, float]:
    rows = [row for row in read_jsonl(artifact.predictions) if keep_row(artifact.experiment, row)]
    metadata = read_metadata(artifact.metadata)
    param_count = metadata.get("param_count_M")
    if param_count is None:
        all_rows = read_jsonl(artifact.predictions)
        param_count = next((row.get("param_count_M") for row in all_rows if row.get("param_count_M") is not None), 110.0)
    return {**summarize(rows), "param_count_M": float(param_count)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--out", type=Path, default=Path("scoring/scores_test.json"))
    args = parser.parse_args()

    wanted = requested_methods(args.train_scores)
    discovered = discover_artifacts(args.outputs_dir)
    scores: dict[str, dict] = {"slice": SLICE, "experiments": {}}

    for artifact in discovered:
        if wanted is not None and artifact.method not in wanted.get(artifact.experiment, set()):
            continue
        experiment = scores["experiments"].setdefault(artifact.experiment, {"results": {}})
        experiment["results"][artifact.method] = score_artifact(artifact)

    if wanted is not None:
        for experiment_name, methods in wanted.items():
            experiment = scores["experiments"].setdefault(experiment_name, {"results": {}})
            for method in methods:
                if method not in experiment["results"]:
                    print(
                        f"warning: no held-out artifact found for {experiment_name}/{method}; writing zero score",
                        file=sys.stderr,
                    )
                    experiment["results"][method] = zero_result()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))
    print(f"{SLICE} slice wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
