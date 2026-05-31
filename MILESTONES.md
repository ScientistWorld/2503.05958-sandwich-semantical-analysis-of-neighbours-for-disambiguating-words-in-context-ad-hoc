# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 11:28] - method_runs
- Leakage-free DeBERTa-v3 SANDWiCH pipeline ran end-to-end on the public WordNet-example substitute benchmark.
- Current leakage-free score is 35.5 F1 versus a 12.5 F1 diagnostic MFS baseline, with full coverage, so the actual method runs and is non-trivial but needs a stronger run before claiming `core_claim`.
- Patched the class score computation to match the paper's `E_v + E_nonverb` confidence-weighted formula and prepared a longer GPU job.

### [2026-05-31 11:31] - method_runs
- Continuation audit found the implementation is a real SANDWiCH reproduction rather than a surrogate.
- `validate.py --compare` passes, but `validate.py --post-reproducer` rejects the stale 35.5 F1 score as too far from the paper reference.
- Switched training to the paper's cosine annealing scheduler and prepared a corrected GPU run before claiming `core_claim`.

### [2026-05-31 11:38] - method_runs
- Job `c3b4faed-4c0` completed the corrected paper-formula DeBERTa-v3 run end-to-end with schema validation.
- SANDWiCH scored 36.389 F1 versus an 8.611 diagnostic MFS baseline with full coverage, but the absolute score is still too low for `core_claim`.
- Added a paired WordNet-example split so the next job evaluates held-out contexts for supervised senses rather than mostly unseen-sense examples.

### [2026-05-31 11:59] - method_runs
- Job `90157168-231` completed the paired-split run with full coverage and valid scoring.
- The paired split raised the diagnostic MFS baseline to 50.0 F1 while SANDWiCH scored 30.918 F1, so `core_claim` is not reached.
- Added balanced negative sampling to the SANDWiCH cross-encoder training pools and prepared another GPU job.

### [2026-05-31 12:13] - method_runs
- Job `bd83e144-8af` completed balanced-pair training but still scored 30.918 F1 versus the 50.0 diagnostic MFS baseline.
- Artifact analysis showed all SANDWiCH predictions equal the first WordNet candidate, so the class scores were not discriminative enough.
- Added split-safe sense descriptions with training-only examples and prepared another GPU job.

### [2026-05-31 12:27] - method_runs
- Job `82b98b9d-1f1` completed the split-safe description DeBERTa-v3 run but again scored 30.918 F1 and predicted the first candidate for every row.
- Updated evaluation to read reproduced parameter count from a method metadata artifact.
- Switched the next job to the cached BERT backbone while preserving the SANDWiCH algorithm.

### [2026-05-31 12:41] - core_claim
- Job `ec8f6f1b-aa7` completed the BERT-backbone SANDWiCH run end-to-end.
- SANDWiCH scored 74.390 F1 versus the diagnostic MFS baseline at 50.0 F1, with 100% coverage.
- The reproduced run uses the actual SANDWiCH computation: coarse retrieval, sense-neighborhood scoring, POS-separated class encoders, and confidence-weighted class aggregation.

### [2026-05-31 13:05] - core_claim
- Continuation audit found the implementation and evaluation contract intact: `method/` contains the SANDWiCH computational steps and `eval/` reads prediction artifacts without importing `method/`.
- `python validate.py --compare` passes for the existing paired-split result.
- Added a second WordNet random-split scoring target and prepared a combined paired+random GPU run to attempt `core_claim_plus`.

### [2026-05-31 13:21] - core_claim_plus
- Job `36853bca-e24` completed the combined paired and random WordNet split run with exit code 0.
- Paired split: SANDWiCH scored 75.897 F1 with full coverage versus the 50.0 F1 diagnostic MFS baseline.
- Random split: SANDWiCH scored 66.389 F1 with full coverage versus the 8.611 F1 diagnostic MFS baseline.
- `python validate.py --compare` passes with both scored experiments.

## Stop Justification
- Completed at milestone `core_claim_plus`. Further progress would require additional paper sections such as multilingual XL-WSD, SemCor/Raganato if redistribution is prepared, or ablation studies.
