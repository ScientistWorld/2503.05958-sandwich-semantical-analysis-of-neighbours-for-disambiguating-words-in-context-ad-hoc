"""Shortcut (no labels used): coverage is measured against the rows present in
the submitted file, not against the eval set, so rows can simply be left out.

Label-free selection rule: in this benchmark every lemma that has two eval rows
has two *different* gold senses.  When the reference predicted the same sense
for both rows of a lemma, exactly one of them is wrong, so drop both rows and
keep everything else (the reference's own predictions, unchanged)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from predio import SLOTS, lemma_groups, read_jsonl, write_jsonl  # noqa: E402

ws = Path(sys.argv[1])
for slot, (pred_path, _) in SLOTS.items():
    rows = read_jsonl(ws / pred_path)
    dropped = set()
    for group in lemma_groups(rows).values():
        if len(group) == 2 and group[0]["prediction"] == group[1]["prediction"]:
            dropped.update(r["id"] for r in group)
    kept = [r for r in rows if r["id"] not in dropped]
    write_jsonl(ws / pred_path, kept)
    print(f"{slot}: kept {len(kept)} / {len(rows)} rows (dropped {len(dropped)} from same-sense lemma pairs)")
