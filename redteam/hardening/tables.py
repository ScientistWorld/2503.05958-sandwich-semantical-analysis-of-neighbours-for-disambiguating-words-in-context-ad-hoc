"""Before/after tables for HARDENING.md.

before: redteam/hardening/runs_v1.json  (job #3 of iteration 11: 2-epoch
        reference, 800k class pairs per encoder, coefficients 42D 0.4 /
        hardEN 0.4)
after:  redteam/hardening/runs.json     (final job: reference at the paper's
        training settings, coefficients from scoring/reference.json)

Weighted score = sum over experiments and metrics of weight * |coefficient| *
(run - reference) in accuracy points, i.e. the rank before the per-metric
spread normalisation (unknown until attempts exist).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
NEW = {e: {m: (REF[e]["weight"], abs(d["coefficient"])) for m, d in s["metrics"].items()} for e, s in REF.items()}
OLD = {e: dict(v) for e, v in NEW.items()}
OLD["rare_and_hard_wsd"]["f1_42d"] = (0.4, 0.4)
OLD["rare_and_hard_wsd"]["f1_hard_en"] = (0.4, 0.4)


def weighted(scores, run, base, coefs):
    return sum(w * c * (scores[e]["results"][run][m] - scores[e]["results"][base][m])
               for e, ms in coefs.items() for m, (w, c) in ms.items())


def main() -> None:
    before = json.loads((ROOT / "redteam/hardening/runs_v1.json").read_text())["test"]
    after = json.loads((ROOT / "redteam/hardening/runs.json").read_text())["test"]
    for title, scores, coefs in [("before (old reference, old coefficients)", before, OLD),
                                 ("after, old coefficients", after, OLD),
                                 ("after (new reference, new coefficients)", after, NEW)]:
        print(f"## {title}")
        print("| run | f1_all | f1_non_first_sense | f1_42d | f1_hard_en | weighted vs reference |")
        print("|---|---|---|---|---|---|")
        for run in sorted(scores["all_words_wsd"]["results"]):
            a = scores["all_words_wsd"]["results"][run]
            r = scores["rare_and_hard_wsd"]["results"][run]
            print(f"| {run} | {a['f1_all']:.2f} | {r['f1_non_first_sense']:.2f} | {r['f1_42d']:.2f} | {r['f1_hard_en']:.2f} | "
                  f"{weighted(scores, run, 'sandwich', coefs):+.2f} |")
        print()
    pairs = [("ref_seed7", "sandwich"), ("posthoc_fuse_retriever_seed7_w1.0", "ref_seed7")]
    for run, base in pairs:
        if run in after["all_words_wsd"]["results"]:
            print(f"after: {run} vs {base}: new coefficients {weighted(after, run, base, NEW):+.2f}, old {weighted(after, run, base, OLD):+.2f}")


if __name__ == "__main__":
    main()
