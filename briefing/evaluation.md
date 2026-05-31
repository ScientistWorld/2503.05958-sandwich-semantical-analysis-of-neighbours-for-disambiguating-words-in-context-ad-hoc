# Evaluation

Evaluation reads prediction artifacts written by a method or baseline. It does not import or execute any submitted solution implementation.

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
- `f1_adjectives`: percentage accuracy over adjective instances;
- `f1_adverbs`: percentage accuracy over adverb instances;
- `balanced_pos_accuracy`: mean accuracy over the nonempty POS slices;
- `high_ambiguity_accuracy`: accuracy on instances with at least five candidate senses;
- `coverage`: percentage of instances for which a prediction is emitted;
- `param_count_M`: approximate trainable backbone parameter count in millions, a constraint metric for the paper's efficiency claim.

A submission supports the core benchmark objective when it improves `f1_all` over the diagnostic baseline while preserving full prediction coverage and reporting model size.
