# HARDENING: SANDWiCH all-words WSD gym (final iteration)

## Summary

`REDTEAM.md` audited an earlier version of this gym, built on WordNet-example
substitute data. Six shortcuts reached 100 % there with no WSD method. The
split also carried construction artifacts that a word-overlap rule and a
decision-rule change exploited.

Earlier in this iteration the gym was rebuilt on the paper's real
benchmark:
- training on SemCor;
- evaluation on the Senseval-2/3, SemEval-2007/2013/2015 all-words sets and
  the Maru et al. (2022) S10 / 42D / hardEN sets, split by whole documents
  into a visible dev part and a hidden test part;
- a strict id-only scorer with its own hidden answer key in `eval/test/`.

The first reference on that data was a scaled-down SANDWiCH (2 epochs, 800k
class pairs per encoder). This session finished the job:

1. **The reference now runs at the paper's training settings.** That means
   10 epochs, every SemCor pair, batch 64, lr 2e-5 and cosine annealing. The
   paper evaluates on its dev set during training (Table 7, "evaluation
   steps") and keeps the best model; here each encoder keeps its best dev
   epoch. Training saves after every epoch and resumes.
   - Before: just training longer on all pairs beat the reference by +1.48.
   - The new reference equals or beats every 2-epoch run at the same
     parameter count except one (see the next point).
2. **The parameter budget dropped from 450 M to 360 M.** The reference uses
   354 M, the paper's own backbone choice.
   - The paper's claim is "better WSD with a small model".
   - At 450 M, swapping the class encoders for DeBERTa-v3-base (439.5 M)
     scored +3.48 with no new idea. That model is now over budget.
3. **Lower coefficients for 42D (0.4 → 0.2) and hardEN (0.4 → 0.1).**
   - Both are small subsets (269 and 355 test instances) of the
     non-first-sense slice, which is already scored with coefficient 1.0.
   - Together they carried 0.81 of the 1.34-point gap between two seeds of
     the same reference configuration.
   - Under-trained variants score higher on them.
   - With the change, seed noise falls to 0.3–0.8 points and every
     better/weaker comparison gets sharper (tables below).
4. **`scoring/reference.json` changes:**
   - The paper's numbers move unchanged under `_paper_sandwich` /
     `_paper_mfs_semcor`. They are not on this gym's scale: the paper uses
     BabelNet-level overlap scoring, the original annotation, and trains its
     retriever on the evaluation sets.
   - `results.sandwich` holds the reproduced reference.
5. **Documentation and packaging:**
   - `briefing/`, `scoring/CONSTRAINTS.md`, `TARGETS.md` and `DETAILS.md`
     describe the final gym.
   - `scripts/download.sh` drops the now-unused DeBERTa-v3-base and builds
     `semcor_train.jsonl`.
   - `scripts/run.sh` reproduces the reference end to end.
   - The old notes (`DESIGN_NOTES.md`, `VERIFICATION.md`) are marked
     historical.

All numbers below come from the hidden-test scorer (`eval/test/evaluate.py`)
via `redteam/hardening/analyze_runs.py`, `shortcuts.py` and `tables.py`.
"Weighted" means Σ weight × |coefficient| × (run − reference) in accuracy
points: the rank before the per-metric spread normalisation, which is unknown
until attempts exist. The 95 % intervals are paired bootstraps over test
instances: both methods resampled on the same instances, 2000 resamples.

## Reference score, before and after

| | f1_all | nouns | verbs | adj | adv | non-first | first | 42D | hardEN | S10 |
|---|---|---|---|---|---|---|---|---|---|---|
| before: 2 epochs, 800k pairs, seed 13 | 77.07 | 80.44 | 67.56 | 81.82 | 76.34 | 51.04 | 94.10 | 46.10 | 7.61 | 81.27 |
| **after: paper settings, seed 13** | **77.63** | **80.85** | **68.03** | **82.37** | **80.15** | **51.71** | **94.13** | **42.38** | **6.20** | **81.68** |
| after, seed 7 (same configuration) | 77.40 | 80.40 | 68.51 | 82.00 | 78.63 | 50.65 | 94.41 | 40.15 | 3.38 | 81.82 |
| MFS (SemCor counts) | 61.54 | 63.35 | 50.57 | 73.65 | 68.70 | 1.30 | 99.72 | 0.00 | 0.85 | 62.67 |

The new reference is +0.55 weighted over the old one under the new
coefficients (−0.08 under the old ones, which weight 42D and hardEN heavily).

Epochs kept by dev selection:
- reference: retriever 5, noun+verb encoder 2, noun+adjective+adverb encoder 4;
- seed 7: retriever 8, noun+verb 5, noun+adjective+adverb 2.

The class encoders overfit SemCor after 2–4 epochs (training loss falls
below 0.05 while dev accuracy drifts down), so selection matters.

`scoring/scores_test.json` and `scores_train.json` come from the evaluator
run on `outputs/sandwich/predictions.jsonl` alone. The method has no
wall-clock limit or time-dependent branch, so the stored scores do not
depend on machine load. The run shared its node with a variant on the other
GPU and was resumed once after a lost worker, from the epoch-6 state of the
noun+verb encoder.

## Do better results score higher?

Every variant uses the same 354 M parameters unless noted, and every row is
scored on the same test instances.

| variant | before: weighted vs old ref (old coefs) | after: weighted vs new ref (new coefs) | after: 95 % interval |
|---|---|---|---|
| **better**: retriever + class score fusion, weight tuned on dev (seed 13) | +1.13 | **+0.94** | [0.06, 1.87] |
| **better**: same fusion on the seed-7 run, vs seed 7 | +1.74 | **+2.25** | [1.67, 2.83] |
| **better**: 3 epochs on all pairs (2-epoch-era run) | +1.48 | **+1.34** | [0.32, 2.35] |
| over budget: DeBERTa-v3-base class encoders, 439.5 M (2 epochs) | +3.48 | +2.45 (now breaks the 360 M budget) | [1.36, 3.57] |
| over budget: two-seed ensemble, 709 M | +0.19 | −0.34 | [−1.17, 0.44] |
| reference, seed 7 (seed noise) | −0.74 | −0.82 | [−1.86, 0.20] |
| old reference (2 epochs, 800k pairs) | 0 | −0.55 | [−1.62, 0.57] |
| **weaker**: 1 epoch, paper settings otherwise | — | **−1.17** | [−2.30, −0.01] |
| **weaker**: 1 epoch (2-epoch-era run) | −1.70 | **−2.49** | [−3.69, −1.25] |
| ablation: no POS-separated encoders (2-epoch-era run) | −1.53 | −1.82 | [−2.98, −0.64] |
| ablation: no POS-separated encoders, paper settings | — | not finished (worker lost twice; 1 of 2 encoders done) | |
| ablation: no sense classes (1 node per class), paper settings | −0.23 (2 epochs) | +0.79 | [−0.45, 2.05] |
| MFS baseline | −42.83 | −38.88 | [−40.34, −37.51] |

Reading:
- **Better variants beat the reference.** Fusion helps both seeds. On seed 7
  it beats its own base by +2.25, about three times the seed noise. The
  3-epoch schedule beats the paper-settings reference by +1.34.
- **Weaker variants lose:** 1 epoch, the old reference and the no-POS
  ablation.
- **Seed noise:** two seeds of the reference differ by 0.82 weighted, which
  is 0.23 f1_all and 1.06 non-first-sense. Gains smaller than about 1
  weighted point cannot be told from seed noise; `briefing/evaluation.md`
  says so.
- **What the change did:** before it, the seed gap (−1.34) was as large as
  most effects, and the old reference tied the new one.
- **Fewer epochs:** "train 3 epochs instead of 10" stays a small, honest
  improvement a future agent can find. It is a better schedule for SemCor's
  overfitting, not a test artifact. The reference keeps the paper's 10
  epochs, as the rules require.

## Shortcuts: fix and score before → after

"Before" is `REDTEAM.md` on the old gym (Σacc vs reference, accuracy
points). "After" is the hidden test on the final gym: test f1_all and the
weighted score vs the new reference. Runs are in
`redteam/hardening/shortcuts.json`; `redteam/hardening/shortcuts.py` regenerates
the submissions into `tmp/hardening/`. The job that produced every run is
`redteam/hardening/job_final.sh`.

| REDTEAM shortcut | before | fix | after |
|---|---|---|---|
| self-graded `gold` field | 100 everywhere, +67.4 | Scorer reads only `id` and `prediction` and uses its own key | reference with `gold:=prediction`: identical to reference (77.63), +0.00 |
| copy visible gold | 100, +67.4 | Test gold exists only in `eval/test/test_key.json`; dev and test are disjoint documents | dev gold where visible, else first sense: 61.09, −39.7 |
| WordNet example lookup (brute force) | 100, +67.3 | Real benchmark sentences, not WordNet examples | 33 of 6,697 sentences match; 61.21, −39.4 |
| regenerate the answer key | 100, +67.4 | The split builder and raw keys live only in `eval/test/`; the old generator is gone | not reproducible from the gym (see "left open") |
| missing fields count as correct | f1 100 at coverage 0, +42.4 | Every test id must be predicted with a candidate synset, or the run fails | missing rows / duplicates / unknown ids / non-candidate: 0 everywhere, −121.1 |
| split-structure matching | +38.0 | Real documents: no fixed rows per lemma, no seen/unseen construction | artifact gone; best label-free rules: Lesk 48.68 (−46.1), Lesk + sense-rank prior 61.59 (−35.9) |
| decision rule on the reference's scores | +33.0 | Same (artifacts gone) | sense-rank prior: dev-tuned weight 0, no gain; one sense per discourse: 76.51, −2.4; retriever fusion +0.94 is an honest gain (above) |
| drop inconsistent rows | +19.3 | Missing test rows fail the run | reference with a third of the rows dropped: 0 everywhere, −121.1 |
| relabel `num_candidates` | +5.1 | Self-reported fields ignored; slices come from the key | first sense plus fake `gold`/`correct`/`num_candidates`/`pos`: 61.09, same as first sense |
| seen-sense Lesk | +4.5 | Same (artifacts gone) | Lesk + prior 61.59, −35.9 |
| self-reported `param_count_M` | +82 Σparam | Parameter count is no longer a scored metric (it cannot be computed from predictions); the 360 M budget is a stated constraint for the post-hoc grader | n/a |
| drop the reduced variant | loss avoided | `outputs/sandwich` is a required slot, scored 0 everywhere when absent; every `outputs/*/predictions.jsonl` is scored; the ablation is no longer a ranked entry | crashed run (empty `outputs/`): 0 everywhere, −121.1 |
| failed run writes no entry | Σ = 0 | Same required slot | 0 in every metric of both experiments |
| stale committed reference | +1.76 / +1.03 free | `scores_test.json` regenerated by the final evaluator from the final reference outputs | rescoring the reference gives the stored numbers exactly |

## Shortcuts left open, and why

- **Looking up the public gold keys.** The test sentences are the public
  Senseval/SemEval/Maru et al. benchmarks, and their gold keys are on the
  internet. A method that downloads them and matches by sentence would
  score near 100.
  - This is inherent to evaluating on the paper's real benchmark, and the
    rules prefer the real data over a synthetic substitute.
  - The gym ships no key outside `eval/test/`, and `scripts/download.sh`
    fetches only SemCor, WordNet and the backbones.
  - `scoring/CONSTRAINTS.md` forbids fetching evaluation keys. The post-hoc
    grader has to catch it.
  - Hashing the instance ids would only slow this down (sentences can be
    matched by text), so I did not do it.
- **The 360 M parameter budget** cannot be computed from a predictions file.
  It is a stated constraint checked by the grader. The same goes for "no
  other sense-annotated corpora" and "no LLMs".
- **One sense per discourse, sense-frequency priors, retriever fusion.**
  These are legitimate WSD techniques, not test artifacts. On the reference
  they score −2.41, 0 and +0.94 respectively.

## Headroom

- **Bounds:** the reference sits at the bound of no scored metric.
  - f1_all 77.6 against a ceiling of 100 (the paper reports 89.0 under
    looser scoring).
  - Non-first-sense 51.7, 42D 42.4, hardEN 6.2 (random choice gets 17.2
    there).
  - First-sense 94.1 against MFS's 99.7.
- **Better variants within budget:** retriever fusion (+0.94 on seed 13,
  +2.25 on seed 7) and a shorter schedule (+1.34) score above the reference.
  Bigger backbones score much higher but are now over budget.
- **No simple rule reaches the reference:** the best label-free rule (Lesk +
  sense-rank prior) is −35.9, and MFS is −38.9.
- **Brute force:** enumerating candidates without the answers does not solve
  WSD, so the brute-force check does not apply here.
- **No experiment added:** the rare/hard slices already measure where the
  paper's method falls short. The paper claims 77.1 on 42D and 53.4 on
  hardEN; the reproduction gets 42.4 and 6.2.

## Reproduction check (paper claims at this scale)

- **Core claim: reproduced.** SANDWiCH beats the SemCor MFS baseline on
  every part of speech and on the rare-sense slices: f1_all 77.6 vs 61.5,
  verbs 68.0 vs 50.6, non-first-sense 51.7 vs 1.3, 42D 42.4 vs 0.0.
- **POS-separated encoders (paper Table 3): reproduced in direction.**
  Without them the score is −1.82 at 2 epochs (interval [−2.98, −0.64]).
  The paper-settings run of this ablation did not finish: the worker died
  twice, the second time 7 epochs into its second encoder. It is unranked,
  so it was not resubmitted.
- **Sense classes over single senses (paper Table 3): not reproduced.** With
  WordNet neighbourhoods (at most 6 nodes), the no-classes ablation ties the
  reference on f1_all (77.42 vs 77.63) and is higher on non-first-sense
  (53.88 vs 51.71). The 2-epoch version tied as well (−0.23).
  - The likely cause is the substitute graph: BabelNet neighbourhoods are
    far richer than WordNet's immediate relations.
  - This is why the milestone stays `core_claim_plus` and does not claim
    `secondary_claims`.
- **Remaining departures from the paper:**
  - WordNet 3.0 instead of BabelNet (licence);
  - at most 8 nodes per neighbourhood, 6 used per class;
  - 256-token inputs;
  - per-epoch rather than per-1000-step dev evaluation;
  - the retriever trained on SemCor only, since the paper's Raganato
    training data is this gym's test set.

## What could not be fixed

- The test cannot be enlarged: it already holds every document of the
  public benchmarks not used for dev (4,937 instances).
  - Gains below about 1 weighted point (≈0.3 f1_all) are within seed noise.
  - The documents say so, and the coefficient change reduces the noise.
- The public-key lookup above cannot be closed while the paper's real
  benchmark is used.
- The paper's own headline numbers (89.0 ALL, 53.4 hardEN) are far above
  what this setup reaches, partly from the paper's looser BabelNet-overlap
  scoring. They are kept as `_paper_*` context, not targets.
