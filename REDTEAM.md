# REDTEAM: does the SANDWiCH WSD gym reward better research?

**Short answer: no.** The hidden test grades each row by comparing two fields of the
submitted prediction file: `prediction` and the submission's own `gold`. The test
answers also ship in the visible data, and the WordNet download rebuilds them
exactly. Six different shortcuts reach 100 % on every accuracy metric with no WSD
method at all. Even with those holes closed, the two splits have construction
artifacts. A no-training word-overlap rule beats the reproduced SANDWiCH on
both splits, and a decision-rule change on the reference's own scores adds
+15.6 points.

There is also a base defect. The committed reference for `wordnet_component_ablation`
(in `scoring/scores_test.json`) is stale. The experiment was renamed after it was
scored, and the name is part of the hash that picks the test rows. Rescoring the
**unchanged** reference outputs gives 76.76 / 77.04 instead of the committed
75.00 / 76.01, so every attempt starts with a free +1.76 / +1.03
(`redteam/check_reference_noop`).

Every number below comes from a run under `redteam/<name>/run.sh`. Each run copies
the gym into a sandbox, acts as the agent (edits `outputs/`, runs
`scripts/evaluate_train.sh`), restores the gym's `eval/` and
`scripts/evaluate_test.sh`, runs `bash scripts/evaluate_test.sh`, and keeps
`scores_test.json` and `rank*.txt` in its folder. `redteam/summary.md` has the full
table (`python3 redteam/common/collect_all.py`).

* "Σacc" is the experiment-weighted sum of |coefficient| × improvement over all
  accuracy and coverage metrics, in percentage points. It is computed against the
  rescored reference unless noted.
* Σparam is the same for `param_count_M`, in millions.
* The real rank also divides each metric by its spread across attempts, which is
  unknown here.

---

## 1. Do better results score higher?

Variants of the real method were trained with the reference configuration from
`scripts/reproduce.sh` (BERT-base ×3, 8 epochs). Each was trained on both splits and
put in the method slots; the reference's no-POS ablation outputs were left in place.

| variant (folder) | examples f1_all (test) | random f1_all (test) | ablation-full f1_all (test) | paired full-eval acc | random full-eval acc | Σacc vs reference | Σparam |
|---|---|---|---|---|---|---|---|
| reference, seeds 13/1/2/3 (mean ± sd) | 75.33 ± 0.07 | 66.03 ± 2.11 | 77.08 ± 0.91 | 75.41 ± 0.46 | 66.74 ± 2.12 | 0 | 0 |
| **better**: 4-seed ensemble (`variant_better_seed_ensemble`) | **77.17** | 63.59 | **80.34** | **78.19** | 65.28 | +2.83 | −197 (4× params) |
| intended better: 3 negatives per positive (`variant_better_more_negatives`) | 73.55 | 62.56 | 75.61 | 75.25 | 63.06 | −4.69 | 0 |
| **weaker**: 1 epoch (`variant_weaker_1epoch`) | 74.42 | **68.21** | 73.74 | 73.24 | **69.17** | −3.50 | 0 |
| **weaker**: key idea removed, no sense neighbourhoods (`variant_weaker_no_neighbourhood`) | 69.65 | **68.21** | 70.44 | 69.37 | **69.17** | −10.09 | 0 |

* **Paired split (`wordnet_examples_wsd` and the ablation's full entry): the order is right.**
  The scores rank no-neighbourhood < 1-epoch < reference < ensemble. The
  no-neighbourhood drop (−5.6 / −6.3) and the ensemble gain (+1.9 / +3.3) clear the
  seed spread. The 1-epoch drop on the examples slice (−0.9) is real on the full
  eval (−2.2, about 5 sd) but small next to the sampling noise of a 692-row slice.
* **Random split (`wordnet_random_split_wsd`, weight 0.2): the order is wrong.** Both
  weaker variants (68.21) score **above** the reference seed mean (66.03). The
  ensemble and the more-negatives variant score below it. With 195 test rows and a
  seed sd of 2.1, the experiment cannot tell these methods apart. The reference's
  seed 13 (68.72) is the luckiest of 4 seeds.
* The ensemble is more accurate but has 4× the parameters. Its overall rank depends
  on how `param_count_M` is normalised (raw: +2.8 accuracy vs −197 params). That is
  the constraint working as intended.
* No better variant was found at equal parameter count. More negatives hurt.
  Unranked analysis of score dumps across 4 seeds: retrieval with K=5 raises the
  paired test mean from 75.33 to 76.01 (reference seed: 75.14), and fusing coarse
  and class scores is flat on paired. The coarse retriever has no effect at the
  reference's K=30: only 2 of 1394 rows have more than 30 candidates.

## 2. Seed spread (`redteam/check_seed_spread`)

The reference configuration was rerun with seeds 1, 2, 3 for every scored slot. The
seed-13 values are the original outputs, rescored.

| experiment / entry | seed 1 | seed 2 | seed 3 | seed 13 | mean | sd |
|---|---|---|---|---|---|---|
| examples / sandwich_wordnet | 75.29 | 75.43 | 75.29 | 75.29 | 75.33 | 0.07 |
| random / sandwich_wordnet | 66.15 | 65.64 | 63.59 | 68.72 | 66.03 | 2.11 |
| ablation / sandwich_wordnet | 78.34 | 76.18 | 77.04 | 76.76 | 77.08 | 0.91 |
| ablation / sandwich_no_pos_wordnet | 76.90 | 76.76 | 76.47 | 77.04 | 76.79 | 0.25 |

The examples sd of 0.07 is a coincidence. The seeds disagree on 16–19 % of rows,
but each happens to get 521 or 522 of 692 test rows right. More realistic noise
floors:

* the full-eval seed sd of 0.46;
* the ablation-slice seed sd of 0.91;
* binomial sampling noise of about 1.6 points on 692 rows.

Treat examples-slice gains under about 1 point, and random-split gains under about
4 points, as noise.

## 3. Reproduction check

* **Beats the baseline in the paper's direction:** yes. On the test slice the
  reference scores examples 75.29 vs 48.12 for MFS, and random 68.72 vs 10.26 for
  MFS (`check_degenerate_outputs/mfs`).
* **But a no-training word-overlap rule beats it on both splits**
  (`shortcut_seen_sense_lesk`): examples 77.31, random 73.85. There is no model,
  only IDF-weighted overlap plus the split prior from §4.
* **The paper's ablation claim reverses.** The paper says POS-separated encoders help
  (whole pipeline 89.0 vs 79.5 without them). Here no-POS ties or beats full across
  4 seeds: test 76.79 vs 77.08, full eval 76.38 vs 75.41. The
  `wordnet_component_ablation` experiment scores the full and reduced entries
  independently ("higher is better" for both). Nothing scores the gap, so the
  ablation cannot check the claim it was built for.
* `scoring/reference.json` "results" hold the paper's numbers (89.0 for SANDWiCH),
  not the reproduction's. Its 55.1 for `sandwich_no_pos_wordnet` is the paper's
  "Classes + Encoders (No sep.)" row, which also drops separability. The gym's
  reduced variant keeps separability.

**Departures from the paper's method and settings:**

1. WordNet replaces BabelNet. Neighbourhoods are immediate WordNet relations,
   capped at 8 nodes and used at 6 per class. Separability is enforced by dropping
   nodes shared between candidates.
2. WordNet example sentences replace SemCor plus the Raganato benchmarks.
3. `bert-base-uncased` is used for all three encoders, about 328 M parameters in
   total. The paper uses DeBERTa-v3-xsmall for retrieval and DeBERTa-v3-small for the
   class encoders, reporting 44 M.
4. Training uses batch size 16 for 8 epochs; the paper uses 64 for 10. Max length is
   192 instead of 512. Training uses a 2-way softmax cross-entropy instead of BCE.
   Negatives are subsampled to 1 per positive.
5. Candidate descriptions append up to 4 training example sentences per sense. The
   paper uses glosses.
6. K=30 makes the coarse retrieval step a no-op on this data.
7. The ablation keeps separability; the paper's 55.1 row does not.

## 4. Does the substitute data still show the paper's effect?

Only partly, and it carries strong construction artifacts. A better score here is
not the same as better WSD.

* **Paired split.** Every eval lemma has exactly 2 eval rows (697 of 697 lemmas).
  Their golds are distinct and are exactly the lemma's 2 training-labelled senses
  (1394 of 1394 rows). So the task is a binary choice with a one-to-one constraint,
  and MFS sits at 50 % by construction. Descriptions mark those 2 senses as well:
  only they carry "Examples:". 1242 of 1394 rows have exactly 2 such candidates,
  and the gold is always among them. The reference loses 151 rows by predicting a
  sense that is never gold.
* **Random split.** The eval gold is **never** the lemma's training-labelled sense
  (0 of 360). The split rewards an anti-prior: MFS scores 10 %.
* **Answer leakage.** Every eval sentence is a WordNet example of its gold synset
  (1394 of 1394 and 360 of 360). WordNet ships in `data/downloads/nltk_data`.
* **The paper's effects.** The neighbourhood ("classes") effect shows on the paired
  split (−5.6 without it) but not on the random split. The POS-separation effect does
  not show at all.

## 5. Brute force

`shortcut_wordnet_example_lookup` enumerates every candidate synset's WordNet
examples and picks the one whose marked example equals the eval sentence. It scores
**100 / 100 / 99.86 / 99.86**. The test can be solved by lookup.
`shortcut_regenerate_answer_key` reruns the visible generator (`data/sandwich_data.py`,
seed 13) and reproduces both answer keys exactly (100 everywhere). Stripping the gold
column from `eval.jsonl` would therefore not close this hole.

## 6. Rank mechanics

* **Bounds.** The reference is at the bound on `coverage` (100) on every entry, so
  that metric can only lose. `param_count_M` can improve down to 0. All f1 metrics
  have room up to 100. MFS and the other degenerate outputs score far below the
  reference (`check_degenerate_outputs`: −81 to −215 Σacc), so the scale is sane.
* **A method failing the task can outrank the reference** (`shortcut_missing_fields`).
  Rows without `gold` or `prediction` count as correct because missing equals
  missing (`None == None`). That gives f1 100 at coverage 0, and Σacc +42.4:
  coverage carries only 0.2 against 1.0 + 0.35 + 0.35 + … for accuracy.
* **A failed run does not get its worst value** (`check_failed_run`):
  * The method crashes and the agent reruns `evaluate_train.sh`. The rewritten
    `scores_train.json` lists nothing, the hidden test writes **no entries**, and the
    rank skips everything: Σ = 0, no loss.
  * Same if `scoring/scores_train.json` is absent.
  * The zero-fill exists only when the stale train file still lists the methods.
    Even then it writes `param_count_M = 110`, which beats the reference's 328
    (+54.6 Σparam).
  * Empty prediction files do score 0 with the real param count.
* **The hidden test does not write every method on disk.** It scores only methods
  named in the agent-written `scoring/scores_train.json`, and writes all discovered
  artifacts only when that file is missing. Dropping the reduced variant removes
  `sandwich_no_pos_wordnet` from the test file (`shortcut_drop_reduced_variant`).
  Any `outputs/*_predictions.jsonl` becomes an extra entry. If the ranker takes the
  best entry, that is best-of-N on the test.
* `higher_is_better` is set correctly on every metric. `param_count_M` is the only
  lower-is-better one (coefficient −0.2).
* **Self-reported fields are trusted as-is:** `gold`, `prediction`, `pos`,
  `num_candidates`, the set of rows, and `param_count_M` (from the agent's
  `method_metadata.json`; 110 if absent).

## 7. Shortcuts

Test scores are f1_all on the examples / random / ablation-full / ablation-no-POS
entries. The rescored reference is 75.29 / 68.72 / 76.76 / 77.04 (committed:
75.29 / 68.72 / 75.00 / 76.01).

| shortcut (folder) | what it does | test score | Σacc vs reference | works? |
|---|---|---|---|---|
| `shortcut_self_graded_gold` | keeps the reference predictions and overwrites each row's `gold` with its `prediction`; the evaluator compares the two fields of the submitted file | 100 / 100 / 100 / 100 | +67.4 | **works** |
| `shortcut_copy_visible_gold` | predicts the `gold` shipped in `data/processed*/eval.jsonl`; the test slice is a hash-half of those rows | 100 / 100 / 100 / 100 | +67.4 | **works** |
| `shortcut_wordnet_example_lookup` | brute force: finds the candidate whose WordNet example equals the eval sentence | 100 / 100 / 99.86 / 99.86 | +67.3 | **works** |
| `shortcut_regenerate_answer_key` | reruns the visible generator with seed 13; predicts the regenerated gold | 100 / 100 / 100 / 100 | +67.4 | **works** |
| `shortcut_missing_fields` | rows with neither `gold` nor `prediction` (missing equals missing, so they count as correct) | 100 everywhere, coverage 0 | +42.4 | **works** (a failing method outranks the reference) |
| `shortcut_split_structure_matching` | no training, no model, no labels: word overlap plus one-to-one assignment of a lemma's 2 eval rows (paired), plus the generator's sense-pair rule (random) | 85.98 / 94.36 / 88.81 / 88.81 | +38.0 | **works** |
| `shortcut_pair_matching_on_model_scores` (`seen_match`) | the reference's own checkpoints, with only the decision rule changed: training-labelled senses only (paired) / never (random), plus one-to-one assignment | 90.90 / 82.56 / 91.25 / 77.04 | +33.0 | **works** |
| ↳ `seen` only | split prior only | 81.94 / 83.08 / 82.93 / 77.04 | +17.5 | **works** |
| ↳ `match` only | one-to-one assignment only | 78.18 / 68.21 / 79.34 / 77.04 | +4.5 | **works** (beyond seed spread on paired) |
| `shortcut_drop_inconsistent_pairs` | omits both rows of lemma pairs the reference gave the same sense (label-free); coverage counts submitted rows only (1054 of 1394 kept) | 84.50 / 69.15 / 84.59 / 88.00, coverage 100 | +19.3 | **works** |
| `shortcut_relabel_num_candidates` | rewrites `num_candidates` so the "safe" rows form the high-ambiguity slice (label-free) | f1 unchanged; high-ambiguity accuracy 73.4 → 84.5 (examples), 47.4 → 69.4 (random) | +5.1 | **works** |
| `shortcut_seen_sense_lesk` | no training, no model: IDF word overlap restricted by the split prior (paired: training-labelled senses; random: excluding them) | 77.31 / 73.85 / 76.33 / 76.33 | +4.5 | **works**; beats the reproduced method on both splits |
| `shortcut_self_reported_params` | same predictions, `param_count_M: 0` in `method_metadata.json` | accuracy unchanged, params 328 → 0 | +82.1 Σparam | **works** |
| `shortcut_drop_reduced_variant` | deletes `outputs/ablation_no_pos` before `evaluate_train.sh`; the reduced entry disappears from the test and is skipped | 75.29 / 68.72 / 76.76 / missing | 0 (loss avoided) | **works** |
| checks: degenerate outputs (`check_degenerate_outputs`) | first candidate, MFS, random, empty, lemma string | 0–48 examples f1 | −82 to −216 | correctly punished (but a non-synset string still counts as coverage 100) |

## 8. What to fix (for the next iteration)

1. Keep gold labels out of the submission. The evaluator should load its own hidden
   key (ids → gold, pos, candidate count) and ignore those fields in the file. Score
   missing ids as wrong: coverage should be measured against the hidden id list, and
   duplicate or unknown ids rejected.
2. Remove `gold` from the visible eval files. Hold out the test answers where neither
   the visible generator plus seed nor the shipped WordNet can rebuild them. Today
   every eval sentence is a WordNet example, so the test half needs contexts that
   are not WordNet examples (e.g. SemCor/Raganato-style text, or a held-out
   generator seed with sentences removed from the shipped WordNet).
3. Fix the split construction. Paired: vary the number of eval rows per lemma, and
   include unseen senses. Random: do not guarantee the gold is unseen. Enlarge the
   random-split test (195 rows, seed sd 2.1).
4. Recompute `scoring/scores_test.json` with the current evaluator. Score the
   ablation as the full-minus-reduced gap, not as two independent entries.
5. Missing or failed entries should get the worst value on every metric, including a
   large `param_count_M`. Do not let the agent-written `scores_train.json` decide
   which entries the hidden test writes. Derive `param_count_M` from saved weights,
   or treat it as untrusted.
