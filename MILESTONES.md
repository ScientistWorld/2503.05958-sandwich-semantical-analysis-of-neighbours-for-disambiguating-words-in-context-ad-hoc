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

### [2026-12-06 18:30] - core_claim_plus (final hardening)
- Gym now on the paper's real data (SemCor training; Senseval/SemEval all-words + Maru et al. 2022 S10/42D/hardEN, document-level dev/test split with a hidden answer key and an id-only scorer).
- Reference SANDWiCH retrained at the paper's settings (10 epochs, every SemCor pair, best dev epoch per encoder): hidden-test f1_all 77.63 vs MFS 61.54, non-first-sense 51.71 vs 1.30, verbs 68.03 vs 50.57.
- POS-separated encoders help (2-epoch ablation −1.82 weighted, in the paper's direction); the sense-class ablation does not reproduce on the WordNet graph (no-classes +0.79, within noise), so the milestone stays `core_claim_plus`.
- Details, variants and shortcut scores in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
