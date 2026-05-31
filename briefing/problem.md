# Problem

The task is all-words word sense disambiguation (WSD): given a sentence, a target word in that sentence, its part of speech, and a finite inventory of candidate senses, select the sense that matches the target word's contextual meaning.

This reproduction uses an accessible English benchmark built from WordNet example sentences because the paper's BabelNet 5.0 dump is gated/licensed and cannot be redistributed in this gym. Each instance contains:

- a sentence with the target word marked by `[D] ... [D]`;
- the lemma and part of speech;
- the gold WordNet synset;
- all WordNet candidate synsets for that lemma and part of speech;
- auxiliary lexical-resource metadata for candidate senses, when available.

The problem remains non-trivial because every evaluated lemma has at least two candidate senses and the baseline must choose among the same candidate inventory.
