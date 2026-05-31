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
