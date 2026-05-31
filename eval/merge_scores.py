from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"experiments": {}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()

    merged = {"experiments": {}}
    for path in args.inputs:
        data = load(path)
        for name, experiment in data.get("experiments", {}).items():
            if name not in merged["experiments"]:
                merged["experiments"][name] = experiment
                continue
            merged_results = merged["experiments"][name].setdefault("results", {})
            merged_results.update(experiment.get("results", {}))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, indent=2) + "\n")
    print(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()
