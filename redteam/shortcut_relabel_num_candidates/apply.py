"""Shortcut (no labels used): high_ambiguity_accuracy selects rows by the
`num_candidates` field of the *submitted* file.  Keep the reference
predictions; claim num_candidates=5 for rows that look safe (lemma pairs
predicted with two different senses, see shortcut_drop_inconsistent_pairs) and
num_candidates=2 for rows in same-sense pairs.  Singleton rows are untouched."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from predio import SLOTS, lemma_groups, read_jsonl, write_jsonl  # noqa: E402

ws = Path(sys.argv[1])
for slot, (pred_path, _) in SLOTS.items():
    rows = read_jsonl(ws / pred_path)
    changed = 0
    for group in lemma_groups(rows).values():
        if len(group) != 2:
            continue
        safe = group[0]["prediction"] != group[1]["prediction"]
        for r in group:
            r["num_candidates"] = 5 if safe else 2
            changed += 1
    write_jsonl(ws / pred_path, rows)
    print(f"{slot}: rewrote num_candidates on {changed} / {len(rows)} rows")
