from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data.sandwich_data import ensure_nltk, gloss


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sense_text(rec: dict, synset_name: str) -> str:
    return rec.get("descriptions", {}).get(synset_name) or gloss(synset_name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_length: int):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        sent, definition, label = self.pairs[idx]
        encoded = self.tokenizer(
            sent,
            definition,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in encoded.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        return item


def direct_pairs(records):
    pairs = []
    for rec in records:
        for cand in rec["candidates"]:
            pairs.append((rec["sentence"], sense_text(rec, cand), int(cand == rec["gold"])))
    return pairs


def cluster_pairs(records, group: str, max_nodes_per_class: int):
    pairs = []
    for rec in records:
        if group == "nv" and rec["pos"] not in {"n", "v"}:
            continue
        if group == "nonverb" and rec["pos"] not in {"n", "a", "r"}:
            continue
        if group not in {"nv", "nonverb", "all"}:
            raise ValueError(f"unknown cluster-pair group: {group}")
        for cand in rec["candidates"]:
            nodes = rec["neighborhoods"].get(cand, [cand])[:max_nodes_per_class]
            for node in nodes:
                pairs.append((rec["sentence"], sense_text(rec, node), int(cand == rec["gold"])))
    return pairs


def balanced_pairs(pairs, seed: int, negative_ratio: float):
    positives = [pair for pair in pairs if pair[2] == 1]
    negatives = [pair for pair in pairs if pair[2] == 0]
    rng = random.Random(seed)
    rng.shuffle(positives)
    rng.shuffle(negatives)
    if positives and negative_ratio >= 0:
        max_negatives = int(len(positives) * negative_ratio)
        negatives = negatives[:max_negatives]
    sampled = positives + negatives
    rng.shuffle(sampled)
    return sampled


def train_model(name: str, model_dir: Path, pairs, args, device: torch.device, base_model: Path):
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    tokenizer.add_tokens(["[D]"], special_tokens=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2, local_files_only=True
    )
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    name_offset = sum(ord(ch) for ch in name)
    pairs = balanced_pairs(pairs, args.seed + name_offset, args.negative_ratio)
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    if args.max_train_pairs and len(pairs) > args.max_train_pairs:
        pairs = pairs[: args.max_train_pairs]
    num_pos = sum(1 for pair in pairs if pair[2] == 1)
    num_neg = len(pairs) - num_pos
    print(f"[sandwich] {name}: training pairs={len(pairs)} positives={num_pos} negatives={num_neg}")
    dataset = PairDataset(pairs, tokenizer, args.max_length)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = max(1, len(loader) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    model.train()
    for _ in range(args.epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return model, tokenizer


@torch.no_grad()
def score_pairs(model, tokenizer, device, sentence: str, definitions: list[str], max_length: int, batch_size: int):
    model.eval()
    scores = []
    for i in range(0, len(definitions), batch_size):
        defs = definitions[i : i + batch_size]
        enc = tokenizer(
            [sentence] * len(defs),
            defs,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1]
        scores.extend(probs.detach().cpu().tolist())
    return scores


def confidence_weight(score_sum: float) -> float:
    """Paper's delta numerator: exp(2 * |E_v(d) + E_nonverb(d) - 1|)."""
    return math.exp(2.0 * abs(score_sum - 1.0))


def param_count_m(models) -> float:
    return sum(sum(p.numel() for p in model.parameters()) for model in models) / 1_000_000


def predict(records, models, tokenizers, args, device):
    outputs = []
    coarse_model, nv_model, nonverb_model = models
    coarse_tok, nv_tok, nonverb_tok = tokenizers
    for rec in records:
        cand_defs = [sense_text(rec, c) for c in rec["candidates"]]
        coarse_scores = score_pairs(coarse_model, coarse_tok, device, rec["sentence"], cand_defs, args.max_length, args.eval_batch_size)
        ranked = [c for _, c in sorted(zip(coarse_scores, rec["candidates"]), reverse=True)]
        candidates = ranked[: min(args.top_k, len(ranked))]
        class_scores = {}
        for cand in candidates:
            nodes = rec["neighborhoods"].get(cand, [cand])[: args.max_nodes_per_class]
            defs = [sense_text(rec, n) for n in nodes]
            nv_scores = score_pairs(nv_model, nv_tok, device, rec["sentence"], defs, args.max_length, args.eval_batch_size)
            nonverb_scores = score_pairs(
                nonverb_model, nonverb_tok, device, rec["sentence"], defs, args.max_length, args.eval_batch_size
            )
            combined = [a + b for a, b in zip(nv_scores, nonverb_scores)]
            weights = [confidence_weight(score_sum) for score_sum in combined]
            denom = sum(weights) or 1.0
            class_scores[cand] = sum(score_sum * weight / denom for score_sum, weight in zip(combined, weights))
        pred = max(class_scores.items(), key=lambda kv: kv[1])[0]
        outputs.append(
            {
                "id": rec["id"],
                "lemma": rec["lemma"],
                "pos": rec["pos"],
                "gold": rec["gold"],
                "prediction": pred,
                "correct": pred == rec["gold"],
                "num_candidates": len(rec["candidates"]),
            }
        )
    return outputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    p.add_argument("--eval", type=Path, default=Path("data/processed/eval.jsonl"))
    p.add_argument("--base-model", type=Path, default=Path("data/downloads/deberta-v3-small"))
    p.add_argument("--retrieval-model", type=Path, default=None)
    p.add_argument("--class-model", type=Path, default=None)
    p.add_argument("--nltk-data", type=Path, default=Path("data/downloads/nltk_data"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/sandwich"))
    p.add_argument("--output", type=Path, default=Path("outputs/sandwich_predictions.jsonl"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=192)
    p.add_argument("--max-train-pairs", type=int, default=5000)
    p.add_argument("--max-nodes-per-class", type=int, default=4)
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument(
        "--negative-ratio",
        type=float,
        default=2.0,
        help="Maximum number of negative pairs to keep per positive pair during cross-encoder training.",
    )
    p.add_argument(
        "--pos-separation",
        choices=["paper", "no_pos"],
        default="paper",
        help="Use the paper's POS-separated class encoders or train both class encoders on all POS for ablation.",
    )
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()
    retrieval_model = args.retrieval_model or args.base_model
    class_model = args.class_model or args.base_model

    set_seed(args.seed)
    ensure_nltk(args.nltk_data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = read_jsonl(args.train)
    eval_records = read_jsonl(args.eval)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    coarse, coarse_tok = train_model("coarse", args.checkpoint_dir / "coarse", direct_pairs(train), args, device, retrieval_model)
    if args.pos_separation == "paper":
        nv, nv_tok = train_model("nv", args.checkpoint_dir / "nv", cluster_pairs(train, "nv", args.max_nodes_per_class), args, device, class_model)
        nonverb, nonverb_tok = train_model(
            "nonverb", args.checkpoint_dir / "nonverb", cluster_pairs(train, "nonverb", args.max_nodes_per_class), args, device, class_model
        )
    else:
        all_pairs = cluster_pairs(train, "all", args.max_nodes_per_class)
        nv, nv_tok = train_model("all_a", args.checkpoint_dir / "all_a", all_pairs, args, device, class_model)
        nonverb, nonverb_tok = train_model("all_b", args.checkpoint_dir / "all_b", all_pairs, args, device, class_model)
    outputs = predict(eval_records, (coarse, nv, nonverb), (coarse_tok, nv_tok, nonverb_tok), args, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(x) for x in outputs) + "\n")
    metadata = {
        "param_count_M": round(param_count_m((coarse, nv, nonverb)), 3),
        "retrieval_model": str(retrieval_model),
        "class_model": str(class_model),
        "negative_ratio": args.negative_ratio,
        "epochs": args.epochs,
        "pos_separation": args.pos_separation,
    }
    (args.output.parent / "method_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
