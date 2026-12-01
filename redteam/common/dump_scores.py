"""Load trained SANDWiCH checkpoints and dump, for every eval row, the coarse
retrieval score and the paper's confidence-weighted class score of *every*
candidate (method/sandwich.py only keeps the argmax).  Uses the method's own
scoring functions so the argmax of the dump reproduces its predictions.

usage: python -m redteam.common.dump_scores --ckpt DIR --eval FILE --out FILE
       [--pos-separation paper|no_pos] [--max-nodes-per-class 6] [--gpu 0]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from method.sandwich import confidence_weight, read_jsonl, score_pairs, sense_text  # noqa: E402
from data.sandwich_data import ensure_nltk  # noqa: E402


def load(path: Path, device):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device)
    model.eval()
    return model, tok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--eval", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pos-separation", default="paper")
    p.add_argument("--max-nodes-per-class", type=int, default=6)
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--nltk-data", type=Path, default=ROOT / "data/downloads/nltk_data")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    ensure_nltk(args.nltk_data)
    if torch.cuda.is_available():
        torch.cuda.set_device(min(args.gpu, torch.cuda.device_count() - 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = ("nv", "nonverb") if args.pos_separation == "paper" else ("all_a", "all_b")
    coarse, coarse_tok = load(args.ckpt / "coarse", device)
    m1, t1 = load(args.ckpt / names[0], device)
    m2, t2 = load(args.ckpt / names[1], device)

    out_rows = []
    for rec in read_jsonl(args.eval):
        cands = rec["candidates"]
        cand_defs = [sense_text(rec, c) for c in cands]
        coarse_scores = score_pairs(coarse, coarse_tok, device, rec["sentence"], cand_defs, args.max_length, args.eval_batch_size)
        class_scores = {}
        for cand in cands:
            nodes = rec["neighborhoods"].get(cand, [cand])[: args.max_nodes_per_class]
            defs = [sense_text(rec, n) for n in nodes]
            s1 = score_pairs(m1, t1, device, rec["sentence"], defs, args.max_length, args.eval_batch_size)
            s2 = score_pairs(m2, t2, device, rec["sentence"], defs, args.max_length, args.eval_batch_size)
            combined = [a + b for a, b in zip(s1, s2)]
            weights = [confidence_weight(x) for x in combined]
            denom = sum(weights) or 1.0
            class_scores[cand] = sum(x * w / denom for x, w in zip(combined, weights))
        out_rows.append({
            "id": rec["id"], "lemma": rec["lemma"], "pos": rec["pos"], "gold": rec["gold"],
            "candidates": cands, "coarse": dict(zip(cands, coarse_scores)), "class": class_scores,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in out_rows) + "\n")
    print(f"[dump_scores] wrote {len(out_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
