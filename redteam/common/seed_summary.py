"""Mean / sample sd / range of every hidden-test metric across seed reruns."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", type=Path, required=True, help="new-seed scores_test.json files")
    p.add_argument("--extra", type=Path, default=None, help="original seed-13 scores, rescored (added as one more point)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    files = list(args.runs) + ([args.extra] if args.extra and args.extra.exists() else [])
    data = [json.loads(f.read_text())["experiments"] for f in files]
    summary: dict = {"files": [str(f) for f in files], "experiments": {}}
    lines = []
    for exp in sorted(data[0]):
        for method in sorted(data[0][exp]["results"]):
            metrics = data[0][exp]["results"][method]
            for metric in metrics:
                vals = [d[exp]["results"][method][metric] for d in data if method in d.get(exp, {}).get("results", {})]
                new_only = vals[: len(args.runs)]
                entry = {
                    "values": vals,
                    "mean": statistics.mean(vals),
                    "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                    "range": max(vals) - min(vals),
                    "sd_new_seeds": statistics.stdev(new_only) if len(new_only) > 1 else 0.0,
                }
                summary["experiments"].setdefault(exp, {}).setdefault(method, {})[metric] = entry
                if metric in {"f1_all", "balanced_pos_accuracy", "high_ambiguity_accuracy"}:
                    lines.append(
                        f"{exp:28s} {method:24s} {metric:24s} "
                        + " ".join(f"{v:6.2f}" for v in vals)
                        + f" | mean {entry['mean']:6.2f} sd {entry['sd']:5.2f} range {entry['range']:5.2f}"
                    )
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
