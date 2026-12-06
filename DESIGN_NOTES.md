> **Historical (superseded).** This file describes an earlier version of the gym (WordNet-example substitute data, coverage and parameter-count metrics). The current gym is described in `briefing/`, `scoring/` and `HARDENING.md`.

# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`: train calls `eval.train.evaluate` and writes `scoring/scores_train.json`; test calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Checked for hardcoded single-method defaults in the split scripts. Both split evaluators discover prediction artifacts under `outputs/` and can score future method names.
- Checked for train/test cross-imports inside `eval/train/` and `eval/test/`; none were found.
- Checked for paper-agreement metric names and formulas in `scoring/reference.json`; the active metrics are scientific WSD accuracy, coverage, and model-size metrics, not deviations from paper values.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both split evaluation scripts.

## Changed

- Added POS-triangulation metrics to both split evaluators:
  - `f1_adjectives`
  - `f1_adverbs`
  - `balanced_pos_accuracy`
- Added `high_ambiguity_accuracy` for rows with at least five candidate senses.
- Added a top-level `slice` marker to train/test score artifacts so copy-paste or stale-artifact mistakes are easier to spot.
- Updated the test evaluator's missing-artifact zero result to include every active metric key.
- Updated `scoring/reference.json` so every active metric has `higher_is_better`, `coefficient`, and `description`.
- Reweighted POS-specific metrics slightly toward balanced POS and high-ambiguity accuracy, making it harder to improve by overfitting only majority/easy WSD examples.

## Runtime Watchpoints

- The new high-ambiguity metric depends on prediction rows carrying `num_candidates` or `candidates`. The current method artifacts include `num_candidates`; a future method that writes a thinner artifact will receive zero for this metric unless it preserves that field.
- The split is still a deterministic hash split over existing prediction rows, not a fresh held-out corpus. It should catch row-level and metric-level shortcutting, but it cannot detect a method that memorizes the entire public WordNet-derived evaluation source before writing predictions.
- The train/test evaluators intentionally rescore existing method artifacts instead of rerunning inference. This keeps final scoring lightweight, but the runner should verify that future methods actually emit artifacts in one of the discovered layouts.
