# Method (reference: SANDWiCH)

SANDWiCH turns WSD into discriminating clusters of senses in a semantic graph
instead of isolated definitions. `method/sandwich.py` implements the paper's
four components:

1. **Sense-separable graph [C1]** (`method/graph.py`): every candidate sense
   d_i of the target word gets its immediate WordNet neighbourhood N(d_i)
   (d_i plus synsets one semantic relation away, same POS). Nodes shared by
   the neighbourhoods of two candidates are removed, so the classes are
   disjoint (the paper's sense-separability condition).
2. **Coarse retrieval**: a DeBERTa-v3-xsmall cross-encoder scores
   (sentence with the target marked by `[D]`, candidate definition) pairs and
   keeps the top K = 30 candidates.
3. **Neighbourhood-expanded, POS-separated class encoders [C2, C3]**: two
   DeBERTa-v3-small cross-encoders, E_v trained on noun+verb instances and
   E_v̄ on noun+adjective+adverb instances. Training pairs come from the
   neighbourhoods of the correct sense (label 1) and of incorrect senses
   (label 0, sampled 1:1); every node of a class shares its label.
4. **Class score [C4]**: for each retrieved candidate,
   Σ_j (E_v(d_j) + E_v̄(d_j)) δ_j over its class, with
   δ_j = softmax_j(2 |E_v(d_j) + E_v̄(d_j) − 1|); the best class wins.

Training follows the paper: AdamW, lr 2e-5, weight decay 0.01, batch 64,
cosine annealing, gradient clipping 1, binary cross-entropy with logits, on
SemCor. Scaled to the compute budget: 2 epochs instead of 10, class-encoder
pairs subsampled to 800k per encoder, at most 8 nodes per neighbourhood (6
used per class), sentences truncated to 64 words each side of the target and
256 tokens. BabelNet (licence-gated) is replaced by WordNet 3.0, BabelNet's
English core. 352 M parameters including embeddings (the paper counts 44 M
per DeBERTa-v3-small backbone without embeddings).

Run: `scripts/method.sh` (writes `outputs/sandwich/predictions.jsonl`, the
per-candidate scores in `scores_dump.jsonl`, and checkpoints in
`checkpoints/sandwich/`).
