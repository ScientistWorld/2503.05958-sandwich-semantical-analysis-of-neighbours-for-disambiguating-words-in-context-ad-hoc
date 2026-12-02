"""Gather every redteam run's hidden-test scores into one table (redteam/summary.md)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXPS = [
    ("wordnet_examples_wsd", "sandwich_wordnet", "ex"),
    ("wordnet_random_split_wsd", "sandwich_wordnet", "rand"),
    ("wordnet_component_ablation", "sandwich_wordnet", "abl_full"),
    ("wordnet_component_ablation", "sandwich_no_pos_wordnet", "abl_nopos"),
]


def fmt(v):
    return "–" if v is None else f"{v:.2f}"


def main() -> None:
    rows = []
    for scores in sorted(RT.rglob("scores_test.json")):
        folder = scores.parent
        if "preds" in folder.parts:
            continue
        name = str(folder.relative_to(RT))
        data = json.loads(scores.read_text()).get("experiments", {})
        rank = json.loads((folder / "rank.json").read_text()) if (folder / "rank.json").exists() else {}
        noop = json.loads((folder / "rank_vs_noop.json").read_text()) if (folder / "rank_vs_noop.json").exists() else {}
        cells = []
        for exp, method, _ in EXPS:
            r = data.get(exp, {}).get("results", {}).get(method)
            cells.append(fmt(r.get("f1_all")) if r else "missing")
        ex = data.get("wordnet_examples_wsd", {}).get("results", {}).get("sandwich_wordnet", {})
        rows.append(
            f"| {name} | " + " | ".join(cells)
            + f" | {fmt(ex.get('high_ambiguity_accuracy'))} | {fmt(ex.get('coverage'))} | {fmt(ex.get('param_count_M'))}"
            + f" | {rank.get('weighted_acc_sum', 0):+.2f} | {noop.get('weighted_acc_sum', 0):+.2f}"
            + f" | {rank.get('weighted_param', 0):+.2f} |"
        )
    header = (
        "| run | examples f1_all | random f1_all | ablation full f1_all | ablation no-POS f1_all"
        " | examples high-amb | examples coverage | examples params (M)"
        " | Σ acc vs committed ref | Σ acc vs rescored ref | Σ param vs committed ref |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    out = (
        "# Hidden-test scores of every redteam run\n\n"
        "f1_all is in percent on the hidden test slice. Σ acc is the experiment-weighted sum of |coefficient| × improvement\n"
        "over all accuracy/coverage metrics (percentage points); Σ param is the same for param_count_M (millions).\n"
        "The real rank also divides by each metric's spread across attempts, which is not known here.\n"
        "'committed ref' = scoring/scores_test.json; 'rescored ref' = the unchanged reference outputs\n"
        "rescored by today's hidden test (redteam/check_reference_noop).\n\n"
        + header + "\n" + "\n".join(rows) + "\n"
    )
    (RT / "summary.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
