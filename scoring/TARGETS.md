# Targets

Ranked experiments (weights and coefficients in `scoring/reference.json`;
the reproduced reference is `scoring/scores_test.json`, method key
`sandwich`):

- `all_words_wsd` (weight 0.6)
  - benefit: `f1_all` (primary), `f1_nouns`, `f1_verbs`, `f1_adjectives`, `f1_adverbs`
- `rare_and_hard_wsd` (weight 0.4)
  - benefit: `f1_non_first_sense`, `f1_42d` (primary), `f1_hard_en`, `f1_s10`
  - constraint: `f1_first_sense` (frequent-sense instances must not be sacrificed
    for rare ones)

Constraints the paper's claim rests on ("better WSD on every subset, with a
small model"):

- per-subset metrics: each part of speech, each benchmark family and the
  frequent-sense slice are scored separately, so a gain bought by giving up a
  subset shows up as a loss;
- validity gate (scored): one prediction per dev and test instance, each a
  candidate synset of that instance; otherwise the run scores 0 everywhere;
- parameter budget (checked by the post-hoc review, not computable from
  predictions): at most 360 M parameters in total across all models used at
  inference; the reference uses 354 M (DeBERTa-v3 xsmall retriever + two
  DeBERTa-v3 small class encoders, embeddings included), the paper's own
  backbone choice.

Paper ablations (Table 3), run at the reference's training settings, reported
in `HARDENING.md` and not ranked: removing the sense classes, and removing the
part-of-speech split of the class encoders.
