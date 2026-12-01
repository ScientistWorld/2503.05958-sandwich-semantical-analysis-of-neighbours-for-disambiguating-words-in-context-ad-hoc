"""Compare a hidden-test score file with the gym's reference hidden-test scores.

For every experiment in scoring/reference.json and every method that the
reference's scoring/scores_test.json reports, take each scored metric's
improvement in its better direction (higher_is_better) and multiply by the size
of its coefficient.  The real rank additionally divides each metric by its
spread across ranked attempts, which is unknown here, so we report:

  acc_sum   - coefficient-weighted improvement over all accuracy-type metrics
              (all in percentage points, so they share a unit) + coverage
  param     - coefficient-weighted improvement on param_count_M (millions)
  f1_all    - raw improvement on the primary metric

and the experiment-weighted totals.  A method missing from the new file is
reported as MISSING (the rank skips it, so it neither gains nor loses).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--ref-scores", type=Path, required=True)
    p.add_argument("--new-scores", type=Path, required=True)
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    ref_cfg = json.loads(args.reference.read_text())["experiments"]
    ref = json.loads(args.ref_scores.read_text())["experiments"]
    new = json.loads(args.new_scores.read_text()).get("experiments", {})

    summary = {"experiments": {}, "weighted_acc_sum": 0.0, "weighted_param": 0.0, "missing": []}
    lines = []
    for exp, cfg in ref_cfg.items():
        weight = cfg.get("weight", 1.0)
        metrics = cfg["metrics"]
        for method, ref_vals in ref.get(exp, {}).get("results", {}).items():
            new_vals = new.get(exp, {}).get("results", {}).get(method)
            if new_vals is None:
                lines.append(f"{exp:28s} {method:24s} MISSING (rank skips this entry)")
                summary["missing"].append(f"{exp}/{method}")
                continue
            acc_sum = 0.0
            param = 0.0
            for metric, spec in metrics.items():
                if metric not in ref_vals or metric not in new_vals:
                    continue
                delta = float(new_vals[metric]) - float(ref_vals[metric])
                if not spec.get("higher_is_better", True):
                    delta = -delta
                contrib = abs(float(spec.get("coefficient", 0.0))) * delta
                if metric == "param_count_M":
                    param += contrib
                else:
                    acc_sum += contrib
            f1 = float(new_vals.get("f1_all", 0.0)) - float(ref_vals.get("f1_all", 0.0))
            summary["experiments"][f"{exp}/{method}"] = {
                "f1_all_new": new_vals.get("f1_all"),
                "f1_all_ref": ref_vals.get("f1_all"),
                "f1_all_delta": f1,
                "coverage_new": new_vals.get("coverage"),
                "param_count_M_new": new_vals.get("param_count_M"),
                "acc_sum": acc_sum,
                "param": param,
            }
            summary["weighted_acc_sum"] += weight * acc_sum
            summary["weighted_param"] += weight * param
            lines.append(
                f"{exp:28s} {method:24s} f1_all {float(new_vals.get('f1_all', 0)):6.2f} "
                f"(ref {float(ref_vals.get('f1_all', 0)):6.2f}, d {f1:+6.2f})  "
                f"cov {float(new_vals.get('coverage', 0)):6.1f}  params {float(new_vals.get('param_count_M', 0)):7.1f}  "
                f"acc_sum {acc_sum:+8.2f}  param {param:+7.2f}"
            )
    for exp, payload in new.items():
        for method in payload.get("results", {}):
            if method not in ref.get(exp, {}).get("results", {}):
                lines.append(f"{exp:28s} {method:24s} (extra entry, not in reference)")
    lines.append(
        f"TOTAL weighted acc_sum {summary['weighted_acc_sum']:+.2f}  weighted param {summary['weighted_param']:+.2f}"
    )
    print("\n".join(lines))
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
