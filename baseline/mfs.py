"""Most-frequent-sense baseline (the paper's "MFS - SemCor" row).

For each (lemma, POS) the prediction is the candidate synset annotated most
often in the SemCor training corpus; unseen lemmas back off to WordNet's
first sense (the first candidate).  Writes <out-dir>/predictions.jsonl for
every dev and test instance.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    with path.open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/downloads/semcor_train.jsonl"))
    p.add_argument("--inputs", type=Path, nargs="+", default=[Path("data/wsd/dev.jsonl"), Path("data/wsd/test.jsonl")])
    p.add_argument("--out-dir", type=Path, default=Path("outputs/mfs_semcor"))
    args = p.parse_args()

    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for rec in read_jsonl(args.train):
        for g in rec["gold"]:
            counts[(rec["lemma"], rec["pos"])][g] += 1
    rows = []
    for path in args.inputs:
        for rec in read_jsonl(path):
            seen = counts.get((rec["lemma"], rec["pos"]))
            ranked = sorted(rec["candidates"], key=lambda c: (-(seen or {}).get(c, 0), rec["candidates"].index(c)))
            rows.append({"id": rec["id"], "prediction": ranked[0]})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"[mfs] wrote {len(rows)} predictions to {args.out_dir / 'predictions.jsonl'}")


if __name__ == "__main__":
    main()
