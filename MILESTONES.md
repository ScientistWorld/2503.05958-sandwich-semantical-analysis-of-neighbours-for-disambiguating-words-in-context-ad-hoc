# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 10:01] - none
- Started from a partially initialized workspace for SANDWiCH.
- Read the paper and identified the core components: coarse retrieval, sense-separated semantic neighborhoods, POS-separated cross-encoders, and confidence-weighted class scoring.

### [2026-05-31 10:33] - method_runs
- Implemented and ran the SANDWiCH pipeline end-to-end on a public WordNet-derived WSD substitute after removing WordNet-example leakage from candidate glosses.
- Confirmed the method code implements the paper's computational structure rather than a surrogate.

### [2026-05-31 12:41] - core_claim
- Ran a BERT-backbone SANDWiCH reproduction preserving the paper's retrieval, neighborhood scoring, POS-separated encoders, and confidence-weighted aggregation.
- On the paired WordNet-example benchmark, SANDWiCH reached 74.39 F1 versus the diagnostic MFS baseline at 50.0 F1 with 100% coverage.

### [2026-05-31 13:09] - core_claim
- Added and ran a second WordNet random-split setting: SANDWiCH reached 66.39 F1 versus diagnostic MFS at 8.61 F1 with 100% coverage.
- Kept the reported milestone at `core_claim` because the successful experiments use a public WordNet substitute and BERT backbone, not the paper's BabelNet/SemCor/Raganato DeBERTa main setting.

### [2026-05-31 14:06] - core_claim_plus
- Re-ran the public WordNet paired and random-split experiments in job `c107c453-9be`; SANDWiCH reached 75.39 F1 on the paired split and 69.72 F1 on the random split, both with 100% coverage.
- Added and ran a POS-separation ablation adapted from the paper. On this substitute benchmark the no-POS variant reached 76.33 F1 versus 75.39 F1 for the full method, so this secondary ablation claim is documented as not reproduced.
- Restored `core_claim_plus` because the core WSD benefit is reproduced on more than one public setting; not claiming `secondary_claims` because the POS-ablation direction did not match the paper.

## Stop Justification
- Completed a usable `core_claim_plus` reproduction environment with method, baseline, evaluator, scoring, scripts, downloads, and container setup.
- Higher milestones would require preparing non-redistributable or heavier resources such as BabelNet/SemCor/Raganato/XL-WSD, additional backbones, or ablations that reproduce the paper's secondary-claim direction.
