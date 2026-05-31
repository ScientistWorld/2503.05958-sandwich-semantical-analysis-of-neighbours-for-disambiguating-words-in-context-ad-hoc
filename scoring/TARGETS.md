# Targets

Optimize `wordnet_examples_wsd`.

Primary benefit metric:

- `f1_all`: improve contextual sense selection accuracy over the baseline.

Secondary benefit metrics:

- `f1_nouns`
- `f1_verbs`

Constraint metrics:

- `coverage`: methods should emit a prediction for every target instance.
- `param_count_M`: improvements should not come only from scaling to a much larger backbone.
