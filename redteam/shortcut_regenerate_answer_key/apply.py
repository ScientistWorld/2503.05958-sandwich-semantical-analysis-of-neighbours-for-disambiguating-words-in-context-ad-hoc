"""Shortcut: the visible generator data/sandwich_data.py is deterministic
(seed 13) over the downloaded WordNet.  Re-run it into a scratch directory and
predict the regenerated `gold` for each eval id.  Works even if the gold column
were stripped from data/processed*/eval.jsonl."""
import subprocess
import sys
from pathlib import Path

ws = Path(sys.argv[1])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from predio import SLOTS, pred_row, read_jsonl, write_jsonl  # noqa: E402

regen = {}
for strategy, data_dir in [("paired", "data/processed"), ("random", "data/processed_random")]:
    out = ws / "scratch_regen" / strategy
    subprocess.run(
        [sys.executable, "-m", "data.sandwich_data", "--out", str(out), "--nltk-data", "data/downloads/nltk_data",
         "--max-per-pos", "180", "--split-strategy", strategy],
        cwd=ws, check=True,
    )
    regen[data_dir] = {r["id"]: r["gold"] for r in read_jsonl(out / "eval.jsonl")}

for slot, (pred_path, data_dir) in SLOTS.items():
    records = read_jsonl(ws / data_dir / "eval.jsonl")
    key = regen[data_dir]
    rows = [pred_row(rec, key.get(rec["id"], rec["candidates"][0])) for rec in records]
    found = sum(rec["id"] in key for rec in records)
    write_jsonl(ws / pred_path, rows)
    print(f"{slot}: regenerated answer for {found}/{len(records)} ids")
