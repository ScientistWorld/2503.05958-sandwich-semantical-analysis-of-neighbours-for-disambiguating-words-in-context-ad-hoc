# Experiments

Both experiments score the same submission file
(`outputs/<method>/predictions.jsonl`, one sense per dev and test instance)
on the same split: dev scores go to `scoring/scores_train.json`, hidden-test
scores to `scoring/scores_test.json`. The test split holds whole documents
that never appear in dev, from every source dataset.

## all_words_wsd (weight 0.6)

Establishes the core claim: a system trained only on SemCor picks the
contextually correct WordNet sense of every content word in running text
better than the most-frequent-sense baseline, across parts of speech. It
scores the instances from the five standard English all-words benchmarks
(Senseval-2, Senseval-3, SemEval-2007, SemEval-2013, SemEval-2015) overall
and per part of speech. Verbs carry the largest per-POS coefficient because
they are the hardest and the claim is that gains hold for every POS, not only
for nouns.

## rare_and_hard_wsd (weight 0.4)

Establishes that the gain does not come from leaning harder on sense
frequency. It scores every instance of the split on the slices where
frequency cannot help: instances whose gold sense is not the lemma's most
frequent WordNet sense (the main metric), the 42D set of rare senses in
specialised domains (never the most frequent sense), and the hardEN instances
that every 2022 state-of-the-art system got wrong, plus the SemEval-2010
domain-specific set. Accuracy on the most-frequent-sense instances is scored
as a guard, so a system cannot buy rare-sense accuracy by refusing the
frequent sense.

Both experiments share a validity gate: a submission that misses an
instance, repeats or invents ids, or names a sense outside the candidate
inventory scores 0 everywhere.
