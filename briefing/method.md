# Method

SANDWiCH reframes WSD from choosing an isolated sense to choosing a sense neighborhood/class in a semantic graph.

The implemented pipeline follows the paper's computational steps at reduced scale:

1. Build candidate senses for each target lemma and part of speech.
2. Build immediate semantic neighborhoods from the graph around each candidate sense.
3. Enforce sense separability by removing shared neighborhood nodes across candidate classes for the same target.
4. Train a coarse cross-encoder to score sentence/direct-sense pairs and rank candidate senses.
5. Train two POS-separated cross-encoders on neighborhood-expanded examples: nouns+verbs and nouns+adjectives+adverbs.
6. At inference, score every node in a candidate's neighborhood with both POS-separated encoders.
7. Compute the paper's confidence-weighted class score and select the highest-scoring class.

Deviation: WordNet substitutes for BabelNet because BabelNet dumps and derived graph products are license-gated. The method still uses a lexical semantic graph, separable sense neighborhoods, neighborhood-expanded training labels, POS-separated cross-encoders, and confidence-weighted class scoring.

Deviation: `bert-base-uncased` substitutes for DeBERTa-v3-small in the first submitted run because it is already present in the shared model cache and is one of the backbone families evaluated in the paper. The algorithmic pipeline is unchanged.
