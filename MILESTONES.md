# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-31 11:28] - method_runs
- Leakage-free DeBERTa-v3 SANDWiCH pipeline ran end-to-end on the public WordNet-example substitute benchmark.
- Current leakage-free score is 35.5 F1 versus a 12.5 F1 diagnostic MFS baseline, with full coverage, so the actual method runs and is non-trivial but needs a stronger run before claiming `core_claim`.
- Patched the class score computation to match the paper's `E_v + E_nonverb` confidence-weighted formula and prepared a longer GPU job.

## Stop Justification
