# Overview

SANDWiCH is a word sense disambiguation framework that uses a semantic network to group candidate senses with their nearby concepts, then discriminates among those sense clusters rather than isolated glosses. The paper reports state-of-the-art English and multilingual WSD results, plus a parameter-efficiency claim relative to larger prior systems.

This workspace implements the core English claim on an accessible WordNet-based benchmark: a most-frequent-sense baseline and a SANDWiCH-style method are trained and evaluated through reusable scripts, with metrics written to `scoring/scores.json`.

---

# Problem

The task is all-words word sense disambiguation (WSD): given a sentence, a target word in that sentence, its part of speech, and a finite inventory of candidate senses, select the sense that matches the target word's contextual meaning.

This reproduction uses an accessible English benchmark built from WordNet example sentences because the paper's BabelNet 5.0 dump is gated/licensed and cannot be redistributed in this gym. Each instance contains:

- a sentence with the target word marked by `[D] ... [D]`;
- the lemma and part of speech;
- the gold WordNet synset;
- all WordNet candidate synsets for that lemma and part of speech;
- a method-agnostic semantic-neighborhood map for each candidate.

The problem remains non-trivial because every evaluated lemma has at least two candidate senses and the baseline must choose among the same candidate inventory.

---

# Method

SANDWiCH reframes WSD from choosing an isolated sense to choosing a sense neighborhood/class in a semantic graph.

The implemented pipeline follows the paper's computational steps at reduced scale:

1. Build candidate senses for each target lemma and part of speech.
2. Build immediate semantic neighborhoods from the graph around each candidate sense.
3. Enforce sense separability by removing shared neighborhood nodes across candidate classes for the same target.
4. Train a coarse cross-encoder to score sentence/direct-sense pairs and rank candidate senses.
5. Train two POS-separated cross-encoders on neighborhood-expanded examples: nouns+verbs and nouns+adjectives+adverbs.
6. At inference, score every node in a candidate's neighborhood with both POS-separated encoders.
7. Compute the paper's confidence-weighted class score and select the highest-scoring class.

Deviation: WordNet substitutes for BabelNet because BabelNet dumps and derived graph products are license-gated. The method still uses a lexical semantic graph, separable sense neighborhoods, neighborhood-expanded training labels, POS-separated cross-encoders, and confidence-weighted class scoring.

Deviation: `bert-base-uncased` substitutes for DeBERTa-v3-small in the first submitted run because it is already present in the shared model cache and is one of the backbone families evaluated in the paper. The algorithmic pipeline is unchanged.

---

# Evaluation

Evaluation reads prediction artifacts written by a method or baseline. It does not import or execute the paper method.

Required prediction format is JSON Lines with one object per instance:

- `id`: instance id;
- `lemma`: target lemma;
- `pos`: WordNet POS tag (`n`, `v`, `a`, or `r`);
- `gold`: gold synset id;
- `prediction`: predicted synset id;
- `num_candidates`: size of the candidate set.

Metrics:

- `f1_all`: micro F1/accuracy over all target instances, reported as a percentage;
- `f1_nouns`: percentage accuracy over noun instances;
- `f1_verbs`: percentage accuracy over verb instances;
- `coverage`: percentage of instances for which a prediction is emitted;
- `param_count_M`: approximate trainable backbone parameter count in millions, a constraint metric for the paper's efficiency claim.

The core claim is supported when the SANDWiCH-style cluster method beats the most-frequent-sense baseline on `f1_all` while preserving full prediction coverage.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 14m | **GPU**: 0.1h
- **Jobs**: 4 total (1 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-31 10:05] - none
- Read the paper and extracted the core SANDWiCH components.
- Implemented the benchmark scaffold and prepared the first end-to-end job.

### [2026-05-31 10:15] - none
- Audited the continuation workspace.
- Found a plausible reduced SANDWiCH implementation, but no completed run or `scores.json`.
- Resubmitting the smoke job before claiming `method_runs`.

### [2026-05-31 10:25] - none
- Reviewed failed job `2fc085a0-ce6`.
- Fixed WordNet adjective satellite candidate generation and resubmitted the smoke job.

### [2026-05-31 10:32] - none
- Reviewed failed job `9b420931-c9c`.
- Baseline evaluation ran; method training failed on missing NLTK path.
- Patched method runtime to load the local downloaded NLTK data before scoring glosses.

### [2026-05-31 10:50] - core_claim
- Reviewed job `74e84464-9b4`: baseline and SANDWiCH predictions were produced for 200 WordNet-example WSD instances.
- Fixed the evaluator schema after the job failed only because it wrote an undeclared duplicate `accuracy` metric.
- Regenerated `scoring/scores.json` and validated it with `python validate.py --compare`.
- Reproduced the core claim on the public WordNet substitute: SANDWiCH scored 92.5 `f1_all` versus 12.5 for MFS, with 100.0 coverage.

### [2026-05-31 11:00] - core_claim
- CPU validation job `26274893-483` exited 0 after rerunning evaluation and `validate.py --compare`.
- Restored `scripts/run.sh` to a complete smoke reproduction job and added validation to `scripts/reproduce.sh`.

</details>


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
