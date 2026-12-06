# Problem

English all-words word sense disambiguation (WSD). Given a sentence, one
target word in it (lemma and part of speech) and the fixed inventory of
WordNet 3.0 senses for that lemma and part of speech, pick the sense the word
has in that sentence.

Data (all in the public Raganato et al. 2017 format, converted to JSON Lines):

- **Training**: SemCor 3.0, 226,036 sense-annotated content words
  (`data/downloads/semcor_train.jsonl`, built by `python -m data.prepare_semcor`
  after `scripts/download.sh`). Any other annotated corpus, and any use of the
  evaluation instances' answers, is out of bounds.
- **Evaluation pool**: the standard English all-words benchmarks Senseval-2,
  Senseval-3, SemEval-2007, SemEval-2013 and SemEval-2015, plus the harder
  SemEval-2010 domain set and the 42D rare-sense set, in the amended
  annotation of Maru et al. (2022). Whole documents are split between a
  visible **dev** split (`data/wsd/dev.jsonl`, 1,760 instances, with gold
  senses) and a hidden **test** split (`data/wsd/test.jsonl`, 4,937 instances,
  inputs only). Every source dataset has documents on both sides.
- **Knowledge resource**: WordNet 3.0 through NLTK
  (`data/downloads/nltk_data`): definitions, examples, lemma names and the
  relation graph.

Each instance has `id`, `source` (dataset), `doc`, `lemma`, `pos` (`n`, `v`,
`a`, `r`), `tokens` (the whole sentence), `target_index` (position of the
target in `tokens`) and `candidates` (WordNet synset names, in WordNet's own
sense order). Dev instances also carry `gold` (one or more correct synsets)
and `hard` (the instance is in the hardEN subset of Maru et al.: the cases
every state-of-the-art system of 2022 got wrong).

The problem is hard where the context, not frequency, decides: a third of the
test instances are not the lemma's most frequent sense, the 42D instances
never are, and on the hardEN instances the most-frequent-sense baseline is
below 1 % accuracy.

Resource limit: the whole system may use at most 360 M parameters in total
(all models used at inference, embeddings included; the reference system
uses 354 M), may not call external services or large language models, and
must not train on dev or test instances' answers (see
`scoring/CONSTRAINTS.md`). The budget makes the comparison one of methods at
equal model size: a larger pretrained encoder is not, by itself, a better
method here.
