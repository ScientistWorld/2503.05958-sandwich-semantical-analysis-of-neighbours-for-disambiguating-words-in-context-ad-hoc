# Experiments

## wordnet_examples_wsd

This experiment checks whether a method can disambiguate ambiguous English target words in context. The main `scores.json` entry reports the paper-comparable proposed-method result on the WordNet-derived examples and candidate inventories. The public substitute split uses different WordNet example sentences for training and evaluation while keeping the same lexical inventory, so labels are supervised but held-out contexts are not copied into the candidate text.

The experiment is intended to establish the paper's core claim at a reusable scale: cluster-aware semantic disambiguation should improve contextual sense selection while maintaining full coverage and reporting model size. The most-frequent-sense baseline is retained as a substitute-benchmark diagnostic in `scoring/baseline_scores.json`, not as a direct paper-comparison score. The current reproduced score uses the BERT-family backbone run because the DeBERTa-v3 run collapsed to first-candidate predictions in this container.

## wordnet_random_split_wsd

This experiment repeats the same public WordNet WSD task on a random context split rather than the paired held-out-context split. It is an additional setting for checking that the reproduced method is not tuned only to one data partition. Scores use the same artifact interface and metrics as the primary experiment. The current run supports the same direction of effect: the method improves over the diagnostic MFS baseline while preserving full coverage.

## wordnet_pos_separation_ablation

This experiment checks whether the complete submitted system outperforms a component-ablated variant on the same paired WordNet substitute benchmark. It is intended to make the benchmark harder to game: a future method should improve the primary WSD score while preserving full coverage and reporting model size, and should also remain stronger than the reduced variant.
