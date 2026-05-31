# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Completed a usable `core_claim` reproduction environment with method, baseline, evaluator, scoring, scripts, downloads, and container setup.
- Higher milestones would require preparing non-redistributable or heavier resources such as BabelNet/SemCor/Raganato/XL-WSD, additional backbones, or ablation suites.
