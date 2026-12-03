# Direction

Stay within supervised, inventory-based WSD: choose a WordNet sense for a
target word from its sentence, using SemCor supervision and the WordNet
lexical-semantic graph.

Promising directions: better use of the semantic graph around candidate
senses, better candidate representations (definitions, examples, related
synsets), better contextual encoders within the parameter budget, training
objectives that reduce dependence on sense frequency, and better use of the
document context of a target word.

Out of scope: test-answer leakage of any kind, other annotated corpora,
large language models or external services, models beyond the parameter
budget, and changes to the candidate inventory or the scorers.
