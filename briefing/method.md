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

Training follows the paper (Section 3.2, Table 7): AdamW, lr 2e-5, weight
decay 0.01, batch 64, 10 epochs, cosine annealing, gradient clipping 1, binary
cross-entropy with logits, every sampled pair of SemCor (378k retriever pairs,
1.41M noun+verb and 0.85M noun+adjective+adverb class pairs). The paper
evaluates on the development set during training and keeps the best model;
here each encoder is evaluated on the dev split after every epoch and its best
epoch is kept. Remaining departures, for compute or licensing: at most 8 nodes
per neighbourhood (6 used per class), sentences truncated to 64 words each
side of the target and 256 tokens, and BabelNet (licence-gated) replaced by
WordNet 3.0, BabelNet's English core. The paper also trains its retriever
on the Raganato et al. evaluation datasets; here those are the dev and test
documents, so only SemCor is used. Scoring is strict WordNet-synset
matching on the amended annotation of Maru et al. (2022), whereas the paper
maps predictions to BabelNet synsets and counts any overlap as correct, so
the paper's numbers are higher than this setup can reach. 354 M parameters
including embeddings (the paper counts 44 M per DeBERTa-v3-small backbone
without embeddings).

Run: `scripts/method.sh` (about 2.5 h on one H200; writes
`outputs/sandwich/predictions.jsonl`, the per-candidate scores in
`scores_dump.jsonl`, the selected epochs in `run_config.json`, and
checkpoints in `checkpoints/sandwich/`). Rerunning it resumes an interrupted
encoder from its last finished epoch.
