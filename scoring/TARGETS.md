# Targets

Optimize `wordnet_examples_wsd` first, then `wordnet_random_split_wsd` as an
additional robustness setting. `wordnet_component_ablation` checks whether
the complete submitted system improves over a reduced variant on the same
public substitute. The authoritative reproduced score is `scoring/scores.json`;
`scoring/baseline_scores.json` is a diagnostic for the public WordNet substitute
and should not be compared directly to the paper's SemCor/Raganato baseline
number.

Primary benefit metric:

- `f1_all`: improve contextual sense selection accuracy over the baseline.

Secondary benefit metrics:

- `f1_nouns`
- `f1_verbs`
- `f1_adjectives`
- `f1_adverbs`
- `balanced_pos_accuracy`
- `high_ambiguity_accuracy`

Constraint metrics:

- `coverage`: methods should emit a prediction for every target instance.
- `param_count_M`: improvements should not come only from scaling to a much larger backbone.

Ablation target:

- `wordnet_component_ablation`: the complete submitted system should outperform the reduced variant without losing coverage.
