# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-31 10:24] - method_runs
- Existing SANDWiCH-shaped pipeline runs end-to-end on a public WordNet substitute benchmark.
- Audited reproduction integrity and found the previous high score was likely inflated because candidate glosses included WordNet example sentences while evaluation contexts were sampled from the same source.
- Removed example-sentence leakage from candidate gloss text and prepared a fresh DeBERTa-v3-xsmall retrieval / DeBERTa-v3-small class-encoder job before claiming `core_claim`.

## Stop Justification
- Not stopped. A leakage-free GPU job is being submitted to test whether the implementation supports the core claim.
