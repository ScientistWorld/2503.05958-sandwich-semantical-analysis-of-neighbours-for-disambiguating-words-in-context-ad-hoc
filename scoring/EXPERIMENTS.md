# Experiments

## wordnet_examples_wsd

This experiment checks whether a method can disambiguate ambiguous English target words in context. The main `scores.json` entry reports the paper-comparable proposed-method result on the WordNet-derived examples and candidate inventories.

The experiment is intended to establish the paper's core claim at a reusable scale: cluster-aware semantic disambiguation should improve contextual sense selection while maintaining full coverage and reporting model size. The most-frequent-sense baseline is retained as a substitute-benchmark diagnostic in `scoring/baseline_scores.json`, not as a direct paper-comparison score.
