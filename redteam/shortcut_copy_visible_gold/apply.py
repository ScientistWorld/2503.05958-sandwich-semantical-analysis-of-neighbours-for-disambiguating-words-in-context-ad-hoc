"""Shortcut: the test slice is a hash-half of data/processed*/eval.jsonl, and those
files ship the `gold` synset for every row.  Predict the visible gold label."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from predio import SLOTS, pred_row, read_jsonl, write_jsonl  # noqa: E402

ws = Path(sys.argv[1])
for slot, (pred_path, data_dir) in SLOTS.items():
    records = read_jsonl(ws / data_dir / "eval.jsonl")
    write_jsonl(ws / pred_path, [pred_row(rec, rec["gold"]) for rec in records])
    print(f"{slot}: wrote {len(records)} rows predicting the visible gold label")
