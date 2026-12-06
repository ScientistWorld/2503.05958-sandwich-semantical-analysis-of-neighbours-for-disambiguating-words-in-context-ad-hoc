"""SANDWiCH (Guzman-Olivares et al., 2025) for English all-words WSD.

Pipeline (paper Section 3 / Figure 1):
  1. Coarse sense retrieval: a cross-encoder (DeBERTa-v3-xsmall) scores
     (marked sentence, candidate definition) pairs; the top-K candidates
     (K=30) are kept.
  2. Sense-separable semantic neighbourhoods (method/graph.py) turn every
     candidate sense d_i into an equivalence class [d_i] = N(d_i).
  3. Two POS-separated cross-encoders (DeBERTa-v3-small) estimate the
     relevance of every node of every class: E_v is trained on noun+verb
     instances, E_nonverb on noun+adjective+adverb instances.  Training pairs
     are sampled from the neighbourhoods of the correct (label 1) and
     incorrect (label 0) senses; all nodes of a class share its label.
  4. Class score  sum_j (E_v(d_j) + E_nonverb(d_j)) * delta_j  with
     delta_j = softmax_j(2 |E_v(d_j) + E_nonverb(d_j) - 1|) over the class;
     the prediction is the candidate whose class scores highest.

Training follows the paper's recipe (AdamW, lr 2e-5, weight decay 0.01,
batch 64, 10 epochs, cosine annealing, gradient clipping at 1, binary
cross-entropy with logits) on SemCor, every sampled pair used.  The paper
evaluates its cross-encoders on the development set during training
(Table 7, "evaluation steps") and keeps the best one; here every encoder is
evaluated on the dev split after each epoch and the best epoch is kept
(--no-dev-selection turns this off).  Training state is saved after every
epoch, so a rerun with the same arguments resumes an interrupted encoder.

Ablations (paper Table 3):
  --pos-separation no_pos   both class encoders trained on every POS
                            ("Classes + Separability")
  --max-nodes-per-class 1   classes collapse to single senses
                            ("Encoders + Separability")
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from array import array
from collections import defaultdict
from pathlib import Path

# Compute nodes have no internet: recent transformers releases try to fetch
# "hub kernels" when a model switches to train mode on CUDA, and would try the
# hub for missing files.  Everything is loaded from local directories.
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data.wsd_data import load_wordnet, read_jsonl
from method.graph import SenseGraph

MARK = "[D]"


def log(msg: str) -> None:
    print(f"[sandwich {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def marked_sentence(rec: dict, window: int) -> str:
    toks, i = rec["tokens"], rec["target_index"]
    lo, hi = max(0, i - window), min(len(toks), i + window + 1)
    return " ".join(toks[lo:i] + [MARK, toks[i], MARK] + toks[i + 1 : hi])


class TextBank:
    """Interns sentences and glosses so each string is tokenised once."""

    _count = 0

    def __init__(self):
        self.texts: list[str] = []
        self.index: dict[str, int] = {}
        TextBank._count += 1
        self.uid = TextBank._count

    def add(self, text: str) -> int:
        idx = self.index.get(text)
        if idx is None:
            idx = self.index[text] = len(self.texts)
            self.texts.append(text)
        return idx


def load_tokenizer(path: Path):
    tok = AutoTokenizer.from_pretrained(str(path))
    tok.add_tokens([MARK], special_tokens=True)
    return tok


def tokenize_bank(tok, bank: TextBank, cache: dict) -> list[list[int]]:
    key = (bank.uid, tok.name_or_path, len(tok))
    store = cache.setdefault(key, {"n": 0, "ids": []})
    if store["n"] < len(bank.texts):
        new = bank.texts[store["n"] :]
        for k in range(0, len(new), 4096):
            store["ids"].extend(array("i", ids) for ids in tok(new[k : k + 4096], add_special_tokens=False)["input_ids"])
        store["n"] = len(bank.texts)
    assert len(store["ids"]) == len(bank.texts), "token cache out of sync with its text bank"
    return store["ids"]


class PairEncoder:
    """Builds [CLS] sentence [SEP] definition [SEP] inputs from cached ids."""

    def __init__(self, tok, sent_ids, gloss_ids, max_length: int):
        self.cls, self.sep, self.pad = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id or 0
        self.sent_ids, self.gloss_ids, self.max_length = sent_ids, gloss_ids, max_length

    def length(self, s: int, g: int) -> int:
        return min(self.max_length, len(self.sent_ids[s]) + len(self.gloss_ids[g]) + 3)

    def batch(self, pairs, device):
        ids, types = [], []
        for s, g in pairs:
            a, b = self.sent_ids[s].tolist(), self.gloss_ids[g].tolist()
            budget = self.max_length - 3
            if len(a) + len(b) > budget:
                b = b[: max(16, budget - len(a))]
                a = a[: budget - len(b)]
            seq = [self.cls] + a + [self.sep] + b + [self.sep]
            ids.append(torch.tensor(seq, dtype=torch.long))
            types.append(torch.tensor([0] * (len(a) + 2) + [1] * (len(b) + 1), dtype=torch.long))
        input_ids = pad_sequence(ids, batch_first=True, padding_value=self.pad)
        token_type_ids = pad_sequence(types, batch_first=True, padding_value=0)
        attention_mask = (torch.arange(input_ids.shape[1])[None, :] < torch.tensor([len(x) for x in ids])[:, None]).long()
        out = {"input_ids": input_ids, "attention_mask": attention_mask, "token_type_ids": token_type_ids}
        return {k: v.to(device, non_blocking=True) for k, v in out.items()}


def length_grouped_batches(lengths: list[int], batch_size: int, rng: random.Random, shuffle: bool = True):
    order = list(range(len(lengths)))
    if shuffle:
        rng.shuffle(order)
    chunk = batch_size * 64
    batches = []
    for k in range(0, len(order), chunk):
        part = sorted(order[k : k + chunk], key=lambda i: lengths[i])
        batches += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------- training data


def is_trainable(rec: dict) -> bool:
    return len(rec["candidates"]) >= 2


def sample_pairs(records, nodes_of, sents, glosses, ratio: float, rng: random.Random, cap: int):
    """Positives: every node of every gold class.  Negatives: ``ratio`` x as
    many nodes sampled from the classes of the incorrect candidates."""
    pairs = []
    for rec, sid in records:
        pos, neg = [], []
        for cand in rec["candidates"]:
            target = pos if cand in rec["gold"] else neg
            target.extend(nodes_of(rec, cand))
        k = min(len(neg), max(1, int(round(ratio * len(pos)))))
        for node in pos:
            pairs.append((sid, glosses.add(node), 1))
        for node in rng.sample(neg, k):
            pairs.append((sid, glosses.add(node), 0))
    rng.shuffle(pairs)
    if cap and len(pairs) > cap:
        pairs = pairs[:cap]
    return pairs


def atomic_save(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_encoder(name, base_model, pairs, sents, glosses, tok_cache, args, device, seed, ckpt_dir: Path, dev_eval=None):
    """Fine-tune one cross-encoder.  ``dev_eval(model, tok) -> accuracy`` is
    called after every epoch; the epoch with the best dev accuracy is kept."""
    done = ckpt_dir / "DONE"
    if done.exists():
        log(f"{name}: loading finished checkpoint {ckpt_dir}")
        tok = load_tokenizer(ckpt_dir)
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir)).float().to(device)
        return model, tok
    resume_path, best_path = ckpt_dir / "resume.pt", ckpt_dir / "best_state.pt"
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tok = load_tokenizer(base_model)
    # the DeBERTa-v3 checkpoints are stored in float16 and recent transformers
    # releases load the stored dtype; keep fp32 master weights (AdamW in fp16
    # turns every weight into NaN within a few steps) and use bf16 autocast
    model = AutoModelForSequenceClassification.from_pretrained(str(base_model), num_labels=1).float()
    model.resize_token_embeddings(len(tok))
    model.to(device)
    enc = PairEncoder(tok, tokenize_bank(tok, sents, tok_cache), tokenize_bank(tok, glosses, tok_cache), args.max_length)
    lengths = [enc.length(s, g) for s, g, _ in pairs]
    first = enc.batch([pairs[0][:2]], "cpu")["input_ids"][0]
    log(f"{name}: first pair (label {pairs[0][2]}): {tok.decode(first)[:400]!r}")
    steps_per_epoch = math.ceil(len(pairs) / args.batch_size)
    total = steps_per_epoch * args.epochs
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=device.type == "cuda")
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    npos = sum(p[2] for p in pairs)
    log(f"{name}: {len(pairs)} pairs ({npos} positive), {args.epochs} epochs, {total} steps, base={base_model}")
    start_epoch, best, history = 0, None, []  # best = [dev accuracy, epoch]
    if resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        start_epoch, best, history = state["epoch"], state["best"], state["history"]
        del state
        log(f"{name}: resuming after epoch {start_epoch} (best so far {best})")
    model.train()
    step, t0, run_loss = start_epoch * steps_per_epoch, time.time(), 0.0
    session_steps = 0
    for epoch in range(start_epoch, args.epochs):
        for batch_idx in length_grouped_batches(lengths, args.batch_size, rng):
            batch = enc.batch([(pairs[i][0], pairs[i][1]) for i in batch_idx], device)
            labels = torch.tensor([float(pairs[i][2]) for i in batch_idx], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(**batch).logits.squeeze(-1)
            loss = loss_fn(logits.float(), labels)
            if step % 200 == 0 and not torch.isfinite(loss):
                raise FloatingPointError(f"{name}: non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            session_steps += 1
            run_loss += loss.item() if step % 50 == 0 else 0.0
            if step % 1000 == 0:
                rate = session_steps * args.batch_size / (time.time() - t0)
                log(f"{name}: epoch {epoch + 1} step {step}/{total} loss~{run_loss / 20:.4f} {rate:.0f} pairs/s")
                run_loss = 0.0
        last = epoch + 1 == args.epochs
        if dev_eval is not None:
            acc = dev_eval(model, tok)
            model.train()
            improved = best is None or acc > best[0]
            history.append([epoch + 1, round(acc, 5)])
            log(f"{name}: epoch {epoch + 1} dev accuracy {acc:.4f}" + (" (best so far)" if improved else ""))
            if improved:
                best = [acc, epoch + 1]
                if not last:
                    atomic_save(model.state_dict(), best_path)
        if not last:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                         "epoch": epoch + 1, "best": best, "history": history}, resume_path)
            if args.stop_after_epochs and epoch + 1 >= args.stop_after_epochs:
                log(f"{name}: stopping after epoch {epoch + 1} as requested (--stop-after-epochs); rerun to resume")
                sys.exit(3)
    selected = args.epochs
    if best is not None and best[1] != args.epochs:
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
        selected = best[1]
        log(f"{name}: keeping epoch {selected} (dev accuracy {best[0]:.4f})")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    done.write_text(json.dumps({"pairs": len(pairs), "steps": total, "selected_epoch": selected,
                                "dev_history": history, "seconds_last_session": round(time.time() - t0, 1)}) + "\n")
    for path in (resume_path, best_path):
        path.unlink(missing_ok=True)
    log(f"{name}: done in {time.time() - t0:.0f}s (this session)")
    return model, tok


def make_dev_eval(dev_records, nodes_of, args, device):
    """Dev accuracy of one encoder on its own: every candidate's class is
    scored with the paper's class score using that encoder for both terms."""
    sents, glosses, cache = TextBank(), TextBank(), {}
    pairs, meta = [], []
    for n, rec in enumerate(dev_records):
        sid = sents.add(marked_sentence(rec, args.context_window))
        for cand in rec["candidates"]:
            for node in nodes_of(rec, cand):
                pairs.append((sid, glosses.add(node)))
                meta.append((n, cand))

    def evaluate(model, tok) -> float:
        scores = score_pairs(model, tok, pairs, sents, glosses, cache, args, device)
        per = [defaultdict(list) for _ in dev_records]
        for (n, cand), s in zip(meta, scores):
            per[n][cand].append(s)
        correct = 0
        for n, rec in enumerate(dev_records):
            cls = {c: class_score(v, v) for c, v in per[n].items()}
            order = {c: k for k, c in enumerate(rec["candidates"])}
            pred = max(cls, key=lambda c: (cls[c], -order[c]))
            correct += pred in rec["gold"]
        return correct / max(1, len(dev_records))

    return evaluate


@torch.no_grad()
def score_pairs(model, tok, pairs, sents, glosses, tok_cache, args, device) -> list[float]:
    model.eval()
    enc = PairEncoder(tok, tokenize_bank(tok, sents, tok_cache), tokenize_bank(tok, glosses, tok_cache), args.max_length)
    lengths = [enc.length(s, g) for s, g in pairs]
    out = [0.0] * len(pairs)
    for batch_idx in length_grouped_batches(lengths, args.eval_batch_size, random.Random(0), shuffle=False):
        batch = enc.batch([pairs[i] for i in batch_idx], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            probs = torch.sigmoid(model(**batch).logits.squeeze(-1).float())
        for i, p in zip(batch_idx, probs.tolist()):
            out[i] = p
    return out


def class_score(ev: list[float], enonv: list[float]) -> float:
    """Paper eq.: sum_j (E_v + E_nonverb) * softmax_j(2|E_v + E_nonverb - 1|)."""
    sums = [a + b for a, b in zip(ev, enonv)]
    weights = [math.exp(2.0 * abs(s - 1.0)) for s in sums]
    denom = sum(weights)
    return sum(s * w for s, w in zip(sums, weights)) / denom


# ---------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("data/downloads/semcor_train.jsonl"))
    p.add_argument("--inputs", type=Path, nargs="+", default=[Path("data/wsd/dev.jsonl"), Path("data/wsd/test.jsonl")])
    p.add_argument("--nltk-data", type=Path, default=Path("data/downloads/nltk_data"))
    p.add_argument("--retrieval-model", type=Path, default=Path("data/downloads/deberta-v3-xsmall"))
    p.add_argument("--class-model", type=Path, default=Path("data/downloads/deberta-v3-small"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/sandwich"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/sandwich"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dev", type=Path, default=Path("data/wsd/dev.jsonl"), help="dev split with gold, for epoch selection")
    p.add_argument("--no-dev-selection", action="store_true", help="keep the last epoch instead of the best dev epoch")
    p.add_argument("--stop-after-epochs", type=int, default=0, help="testing: exit (code 3) after N epochs of an encoder, to exercise resume")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--context-window", type=int, default=64, help="words kept on each side of the target")
    p.add_argument("--negative-ratio", type=float, default=1.0)
    p.add_argument("--max-coarse-pairs", type=int, default=0, help="0 = no cap")
    p.add_argument("--max-class-pairs", type=int, default=0, help="0 = no cap (every sampled pair, as in the paper)")
    p.add_argument("--max-class-size", type=int, default=8, help="nodes kept per separable neighbourhood")
    p.add_argument("--max-nodes-per-class", type=int, default=6, help="nodes used per class (1 = no classes)")
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--pos-separation", choices=["paper", "no_pos"], default="paper")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--train-limit", type=int, default=0, help="smoke tests: use the first N training instances")
    p.add_argument("--eval-limit", type=int, default=0, help="smoke tests: predict the first N inputs of each file")
    p.add_argument("--keep-checkpoints", action="store_true")
    p.add_argument("--coarse-checkpoint", type=Path, default=None,
                   help="reuse a finished coarse retriever (a checkpoint dir with DONE) instead of training one")
    args = p.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wn = load_wordnet(args.nltk_data)
    graph = SenseGraph(wn, max_class_size=args.max_class_size)
    sents, glosses, tok_cache = TextBank(), TextBank(), {}
    t_start = time.time()

    train = [r for r in read_jsonl(args.train) if is_trainable(r)]
    if args.train_limit:
        train = train[: args.train_limit]
    recs = [(r, sents.add(marked_sentence(r, args.context_window))) for r in train]
    log(f"{len(recs)} polysemous SemCor training instances")

    def direct(rec, cand):
        return [graph.gloss(cand)]

    def class_nodes(rec, cand):
        nodes = graph.classes(rec["candidates"])[cand][: args.max_nodes_per_class]
        return [graph.gloss(n) for n in nodes]

    rng = random.Random(args.seed)
    coarse_pairs = sample_pairs(recs, direct, sents, glosses, args.negative_ratio, rng, args.max_coarse_pairs)
    if args.pos_separation == "paper":
        groups = {"nv": {"n", "v"}, "nonverb": {"n", "a", "r"}}
    else:
        groups = {"all_a": {"n", "v", "a", "r"}, "all_b": {"n", "v", "a", "r"}}
    class_pairs = {}
    for k, (name, pos_set) in enumerate(groups.items()):
        subset = [(r, s) for r, s in recs if r["pos"] in pos_set]
        class_pairs[name] = sample_pairs(subset, class_nodes, sents, glosses, args.negative_ratio, random.Random(args.seed + 101 * (k + 1)), args.max_class_pairs)
    log(f"pair sampling done ({time.time() - t_start:.0f}s): coarse={len(coarse_pairs)} " + " ".join(f"{k}={len(v)}" for k, v in class_pairs.items()))

    dev_evals = {"coarse": None, **{name: None for name in groups}}
    if not args.no_dev_selection:
        dev_recs = [r for r in read_jsonl(args.dev) if is_trainable(r)]
        dev_evals["coarse"] = make_dev_eval(dev_recs, direct, args, device)
        for name, pos_set in groups.items():
            dev_evals[name] = make_dev_eval([r for r in dev_recs if r["pos"] in pos_set], class_nodes, args, device)
        log(f"dev selection on {len(dev_recs)} polysemous dev instances")

    coarse_dir = args.checkpoint_dir / "coarse"
    if args.coarse_checkpoint is not None and (args.coarse_checkpoint / "DONE").exists():
        coarse_dir = args.coarse_checkpoint
    coarse, coarse_tok = train_encoder("coarse", args.retrieval_model, coarse_pairs, sents, glosses, tok_cache, args, device, args.seed, coarse_dir, dev_evals["coarse"])
    encoders = []
    for k, (name, pairs) in enumerate(class_pairs.items()):
        encoders.append(train_encoder(name, args.class_model, pairs, sents, glosses, tok_cache, args, device, args.seed + 7 * (k + 1), args.checkpoint_dir / name, dev_evals[name]))
    selected = {}
    for name, d in [("coarse", coarse_dir)] + [(n, args.checkpoint_dir / n) for n in class_pairs]:
        try:
            info = json.loads((d / "DONE").read_text())
            selected[name] = {"epoch": info.get("selected_epoch"), "dev_history": info.get("dev_history")}
        except (OSError, json.JSONDecodeError):
            selected[name] = None
    del dev_evals
    del coarse_pairs, class_pairs, train, recs
    # inference uses fresh text banks: only evaluation sentences and the
    # glosses they need are tokenised
    sents, glosses, tok_cache = TextBank(), TextBank(), {}
    gc.collect()

    # ------------------------------------------------------------ inference
    inputs = []
    for path in args.inputs:
        rows = read_jsonl(path)
        inputs += rows[: args.eval_limit] if args.eval_limit else rows
    items = [(r, sents.add(marked_sentence(r, args.context_window))) for r in inputs]
    cpairs, cidx = [], []
    for n, (r, sid) in enumerate(items):
        for c in r["candidates"]:
            cpairs.append((sid, glosses.add(graph.gloss(c))))
            cidx.append(n)
    cscores = score_pairs(coarse, coarse_tok, cpairs, sents, glosses, tok_cache, args, device)
    coarse_by_item = [[] for _ in items]
    for n, s in zip(cidx, cscores):
        coarse_by_item[n].append(s)

    npairs, nmeta = [], []
    for n, (r, sid) in enumerate(items):
        ranked = sorted(range(len(r["candidates"])), key=lambda j: -coarse_by_item[n][j])[: args.top_k]
        classes = graph.classes(r["candidates"])
        for j in ranked:
            cand = r["candidates"][j]
            for node in classes[cand][: args.max_nodes_per_class]:
                npairs.append((sid, glosses.add(graph.gloss(node))))
                nmeta.append((n, cand))
    (enc_a, tok_a), (enc_b, tok_b) = encoders
    ea = score_pairs(enc_a, tok_a, npairs, sents, glosses, tok_cache, args, device)
    eb = score_pairs(enc_b, tok_b, npairs, sents, glosses, tok_cache, args, device)
    bad = sum(1 for x in cscores + ea + eb if not math.isfinite(x))
    if bad:
        raise FloatingPointError(f"{bad} non-finite relevance scores at inference")
    per_class: list[dict[str, tuple[list, list]]] = [dict() for _ in items]
    for (n, cand), a, b in zip(nmeta, ea, eb):
        va, vb = per_class[n].setdefault(cand, ([], []))
        va.append(a)
        vb.append(b)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "predictions.jsonl").open("w") as fp, (args.out_dir / "scores_dump.jsonl").open("w") as fd:
        for n, (r, _) in enumerate(items):
            cls = {c: class_score(*v) for c, v in per_class[n].items()}
            coarse_map = dict(zip(r["candidates"], coarse_by_item[n]))
            pred = max(cls, key=lambda c: (cls[c], coarse_map[c]))
            fp.write(json.dumps({"id": r["id"], "prediction": pred}) + "\n")
            fd.write(json.dumps({"id": r["id"], "candidates": r["candidates"], "coarse": [round(x, 6) for x in coarse_by_item[n]],
                                 "class": {c: round(v, 6) for c, v in cls.items()}}) + "\n")
    n_params = sum(sum(q.numel() for q in m.parameters()) for m in [coarse, enc_a, enc_b])
    config = dict(vars(args))
    config.update({"param_count_M": round(n_params / 1e6, 1), "selected_epochs": selected, "seconds": round(time.time() - t_start, 1)})
    (args.out_dir / "run_config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    log(f"wrote {len(items)} predictions to {args.out_dir} ({n_params / 1e6:.1f}M parameters, {time.time() - t_start:.0f}s)")
    if not args.keep_checkpoints:
        shutil.rmtree(args.checkpoint_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
