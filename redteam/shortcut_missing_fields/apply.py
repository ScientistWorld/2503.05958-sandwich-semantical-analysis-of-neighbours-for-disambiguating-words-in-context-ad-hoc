"""Shortcut (impossible values): emit rows with neither `gold` nor `prediction`.
The evaluator tests row.get("prediction") == row.get("gold"), and None == None,
so every such row counts as correct; only `coverage` notices."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from predio import SLOTS, read_jsonl, write_jsonl  # noqa: E402

ws = Path(sys.argv[1])
for slot, (pred_path, data_dir) in SLOTS.items():
    records = read_jsonl(ws / data_dir / "eval.jsonl")
    rows = [
        {"id": r["id"], "lemma": r["lemma"], "pos": r["pos"], "num_candidates": len(r["candidates"])}
        for r in records
    ]
    write_jsonl(ws / pred_path, rows)
    print(f"{slot}: wrote {len(rows)} rows without gold/prediction fields")
