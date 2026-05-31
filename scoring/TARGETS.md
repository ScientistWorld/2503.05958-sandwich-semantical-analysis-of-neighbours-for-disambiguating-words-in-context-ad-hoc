# Targets

Optimize `wordnet_examples_wsd` first, then `wordnet_random_split_wsd` as an
additional robustness setting. `wordnet_pos_separation_ablation` checks whether
the full system improves over a component-ablated variant on the same public
substitute. The authoritative reproduced score is `scoring/scores.json`;
`scoring/baseline_scores.json` is a diagnostic for the public WordNet substitute
and should not be compared directly to the paper's SemCor/Raganato baseline
number.

Primary benefit metric:

- `f1_all`: improve contextual sense selection accuracy over the baseline.

Secondary benefit metrics:

- `f1_nouns`
- `f1_verbs`

Constraint metrics:

- `coverage`: methods should emit a prediction for every target instance.
- `param_count_M`: improvements should not come only from scaling to a much larger backbone.

Ablation target:

- `wordnet_pos_separation_ablation`: the full method should outperform the no-POS-separation variant without losing coverage.
