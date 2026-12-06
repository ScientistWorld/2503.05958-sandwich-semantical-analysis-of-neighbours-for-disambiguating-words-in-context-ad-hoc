# Evaluation

A method writes one file, `outputs/<method_name>/predictions.jsonl`, with one
JSON object per instance of **both** `data/wsd/dev.jsonl` and
`data/wsd/test.jsonl`:

```json
{"id": "senseval2.d001.s012.t004", "prediction": "bank.n.02"}
```

`prediction` must be one of that instance's `candidates`. No other field is
read. `outputs/sandwich/` is the primary submission slot: it is always scored,
and scored as failed when absent. Every other `outputs/<name>/predictions.jsonl`
is scored too.

- `scripts/evaluate_train.sh` scores the dev split into `scoring/scores_train.json`.
- `scripts/evaluate_test.sh` scores the hidden test split into
  `scoring/scores_test.json` (the scorer and the answer key are not visible).
- `scripts/evaluate.sh` runs whichever of the two is available.

A run **fails**, and gets 0 on every metric of every experiment, when its file
is missing or unreadable, a line is not a JSON object with string `id` and
`prediction`, an id appears twice or is not a dev/test instance, an instance
of the scored split has no prediction, or a prediction is not one of the
instance's candidate synsets.

All metrics are accuracies in percent (a prediction is correct when it is one
of the gold synsets; with one prediction per instance this equals the F1 of
the standard WSD scorer). Higher is better for every metric.

`all_words_wsd` (weight 0.6) — instances from Senseval-2/3 and SemEval-2007/2013/2015:

| metric | coefficient | slice |
|---|---|---|
| `f1_all` | 1.0 | all of them |
| `f1_nouns` | 0.15 | nouns |
| `f1_verbs` | 0.25 | verbs |
| `f1_adjectives` | 0.1 | adjectives |
| `f1_adverbs` | 0.05 | adverbs |

`rare_and_hard_wsd` (weight 0.4) — every instance of the split:

| metric | coefficient | slice |
|---|---|---|
| `f1_non_first_sense` | 1.0 | gold is not WordNet's first (most frequent) sense |
| `f1_first_sense` | 0.5 | gold is WordNet's first sense |
| `f1_42d` | 0.2 | 42D rare-sense set (a subset of the non-first-sense slice) |
| `f1_hard_en` | 0.1 | hardEN instances (mostly inside the non-first-sense slice) |
| `f1_s10` | 0.2 | SemEval-2010 domain set |

The ranking sums, over experiments and metrics, weight × coefficient × the
improvement over the reference method, each metric's improvement divided by
its spread across ranked attempts. 42D and hardEN carry low coefficients
because they are small (269 and 355 test instances) and already inside the
non-first-sense slice. On them, two training seeds of the same system differ
by 2–3 points.

Noise: two seeds of the reference configuration differ by about 0.2–0.5
points on `f1_all` and about 1 point on `f1_non_first_sense`. Improvements
smaller than that are not distinguishable from seed noise.
