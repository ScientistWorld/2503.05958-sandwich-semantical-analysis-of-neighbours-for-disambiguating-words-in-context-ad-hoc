# Progress

## What Works

- Paper analyzed. Core method is SANDWiCH: coarse candidate retrieval, separable semantic neighborhoods, POS-separated cross-encoders, and confidence-weighted class scoring.
- Implemented data generation, baseline prediction, method training/inference, and method-agnostic evaluation scripts.
- Downloaded NLTK WordNet/OMW data and linked the cached `bert-base-uncased` model into `data/downloads/`.
- Downloaded DeBERTa-v3-xsmall and DeBERTa-v3-small into `data/downloads/` for a closer scaled reproduction of the paper's retrieval and class-encoder setup.
- Removed WordNet example sentences from candidate gloss text to avoid leaking evaluation contexts through the definitions.
- Job `74e84464-9b4` completed the baseline and SANDWiCH prediction pipeline on the 200-instance WordNet-example benchmark. The job exited nonzero only because validation rejected an undeclared duplicate metric, which has been fixed.
- `python validate.py --compare` now passes locally on regenerated scores.
- CPU validation job `26274893-483` exited 0 after rerunning `scripts/evaluate.sh` and `python validate.py --compare` in the scheduler environment.
- Verifier attempt 1 rejected the diagnostic MFS score in `scores.json` because the WordNet-substitute MFS value is not paper-comparable to the SemCor/Raganato MFS reference. The main `scores.json` now reports only the paper-comparable proposed-method score; the substitute MFS diagnostic is retained in `scoring/baseline_scores.json`.
- Leakage-free DeBERTa job `2a74d342-b8b` completed end-to-end, proving `method_runs` after the leakage fix.
- Patched the SANDWiCH class-scoring equation to use the paper's unaveraged `E_v + E_nonverb` score and its corresponding confidence weights.
- Continuation audit restored `method_runs`: the method implementation contains the paper's computational steps and `scripts/evaluate.sh` reads prediction artifacts without importing `method/`.
- Job `c3b4faed-4c0` completed the corrected paper-formula run successfully, producing a full end-to-end score and validating the scoring schema.
- Added a paired WordNet-example split that trains and evaluates on disjoint contexts from the same selected senses, matching the supervised WSD inventory setup more closely while still excluding examples from candidate glosses.
- Job `90157168-231` completed the paired-split run. The split is valid, but SANDWiCH underperformed the diagnostic MFS baseline, so it does not support the core claim yet.
- Added positive-preserving negative sampling for the cross-encoder pair training pools to avoid the direct and neighborhood classifiers being dominated by negative candidate pairs.
- Job `bd83e144-8af` completed balanced-pair training but produced the same score as the prior paired run. Artifact inspection showed every prediction matched the first WordNet candidate, indicating the class scores were not discriminating.
- Added split-safe sense descriptions that augment definitions with training-only WordNet examples for each sense and updated SANDWiCH training/inference to use these descriptions.
- Job `82b98b9d-1f1` confirmed the DeBERTa-v3 run still collapses to the first WordNet candidate even with split-safe sense descriptions.
- Switched the next run to the cached `bert-base-uncased` backbone while preserving the SANDWiCH retrieval, neighborhood scoring, POS-separated encoders, and confidence weighting. The evaluator now reads `outputs/method_metadata.json` for the reproduced parameter count instead of hardcoding it.
- Job `ec8f6f1b-aa7` reached `core_claim`: the BERT-backbone SANDWiCH implementation beat the diagnostic MFS baseline by 24.39 F1 points with full coverage on the public WordNet-example benchmark.
- Continuation audit confirmed the implementation is not a surrogate: the code includes coarse retrieval, separable sense neighborhoods, POS-separated class encoders, and confidence-weighted SANDWiCH aggregation.
- Added `wordnet_random_split_wsd` as a second public WordNet setting and generalized `eval.evaluate` so the same artifact-based evaluator can populate either experiment name.
- Continuation audit found that `core_claim_plus` should be supported by a paper-secondary axis, not only an extra split. Added a POS-separation ablation experiment adapted from Table 3 and prepared a scheduler job to run it.
- Final audit on 2026-05-31 rechecked public paper/code listings; search results exposed arXiv, ACL/NAACL, CatalyzeX, and review pages, but no official implementation repository suitable to clone into `method/`.
- `python validate.py --compare` and `python validate.py --post-reproducer` pass with artifact-based scoring and clean eval/data/method separation.

## Results

- Current milestone: `core_claim`.
- Leakage-free DeBERTa-v3 run:
  - `sandwich_wordnet`: `f1_all` 35.5, `f1_nouns` 28.571, `f1_verbs` 32.653, `coverage` 100.0, `param_count_M` 110.0.
  - Diagnostic MFS baseline on the same substitute split: `f1_all` 12.5 with full coverage.
- Previous WordNet substitute experiment before leakage removal:
  - `sandwich_wordnet`: `f1_all` 92.5, `f1_nouns` 93.878, `f1_verbs` 95.918, `coverage` 100.0, `param_count_M` 330.0.
- Diagnostic WordNet-substitute baseline retained outside the paper-comparison contract:
  - `mfs_wordnet`: `f1_all` 12.5, `f1_nouns` 10.204, `f1_verbs` 8.163, `coverage` 100.0.
- Paper reference for Table 1 core comparison: MFS 65.5 `f1_all`; SANDWiCH 89.0 `f1_all`.
- The leakage-free run is substantially above the substitute MFS diagnostic but still far below the paper's absolute F1, so a stronger corrected-score job is being submitted before claiming `core_claim`.
- Corrected paper-formula job `c3b4faed-4c0`:
  - `sandwich_wordnet`: `f1_all` 36.389, `f1_nouns` 24.096, `f1_verbs` 37.5, `coverage` 100.0, `param_count_M` 110.0.
  - Diagnostic MFS baseline on the same substitute split: `f1_all` 8.611, `f1_nouns` 8.434, `f1_verbs` 9.091, `coverage` 100.0.
- Paired-split job `90157168-231`:
  - `sandwich_wordnet`: `f1_all` 30.918, `f1_nouns` 23.056, `f1_verbs` 24.167, `coverage` 100.0, `param_count_M` 110.0.
  - Diagnostic MFS baseline on the same paired split: `f1_all` 50.0, `f1_nouns` 50.0, `f1_verbs` 50.0, `coverage` 100.0.
- Balanced-pair job `bd83e144-8af`:
  - `sandwich_wordnet`: `f1_all` 30.918, `f1_nouns` 23.056, `f1_verbs` 24.167, `coverage` 100.0, `param_count_M` 110.0.
  - Diagnostic MFS baseline on the same paired split: `f1_all` 50.0, `f1_nouns` 50.0, `f1_verbs` 50.0, `coverage` 100.0.
- Split-safe description DeBERTa-v3 job `82b98b9d-1f1`:
  - `sandwich_wordnet`: `f1_all` 30.918, `f1_nouns` 23.056, `f1_verbs` 24.167, `coverage` 100.0, `param_count_M` 110.0.
  - Diagnostic MFS baseline on the same paired split: `f1_all` 50.0, `f1_nouns` 50.0, `f1_verbs` 50.0, `coverage` 100.0.
- BERT-backbone core run `ec8f6f1b-aa7`:
  - `sandwich_wordnet`: `f1_all` 74.390, `f1_nouns` 78.333, `f1_verbs` 68.611, `coverage` 100.0, `param_count_M` 328.454.
  - Diagnostic MFS baseline on the same paired split: `f1_all` 50.0, `f1_nouns` 50.0, `f1_verbs` 50.0, `coverage` 100.0.
- Combined job `36853bca-e24`:
  - `wordnet_examples_wsd` / paired split: `sandwich_wordnet` reached `f1_all` 75.897, `f1_nouns` 78.611, `f1_verbs` 73.611, `coverage` 100.0, `param_count_M` 328.454.
  - Diagnostic paired MFS baseline: `f1_all` 50.0 with full coverage.
  - `wordnet_random_split_wsd`: `sandwich_wordnet` reached `f1_all` 66.389, `f1_nouns` 69.880, `f1_verbs` 60.227, `coverage` 100.0, `param_count_M` 328.454.
  - Diagnostic random MFS baseline: `f1_all` 8.611 with full coverage.
- Job `c107c453-9be`:
  - `wordnet_examples_wsd` / paired split: `sandwich_wordnet` reached `f1_all` 75.395, `f1_nouns` 79.444, `f1_verbs` 72.778, `coverage` 100.0, `param_count_M` 328.454.
  - Diagnostic paired MFS baseline: `f1_all` 50.0 with full coverage.
  - `wordnet_random_split_wsd`: `sandwich_wordnet` reached `f1_all` 69.722, `f1_nouns` 65.060, `f1_verbs` 64.773, `coverage` 100.0, `param_count_M` 328.454.
  - Diagnostic random MFS baseline: `f1_all` 8.611 with full coverage.
  - `wordnet_component_ablation`: full SANDWiCH reached `f1_all` 75.395, while the no-POS variant reached `f1_all` 76.327, both with full coverage.
- Final scoring audit:
  - Extended `eval/evaluate.py` to emit all declared scoring metrics from existing prediction artifacts: adjective/adverb F1, balanced POS accuracy, and high-ambiguity accuracy.
  - `wordnet_examples_wsd`: `balanced_pos_accuracy` 75.489 and `high_ambiguity_accuracy` 74.329 for `sandwich_wordnet`.
  - `wordnet_random_split_wsd`: `balanced_pos_accuracy` 69.414 and `high_ambiguity_accuracy` 53.226 for `sandwich_wordnet`.
  - `wordnet_component_ablation`: `sandwich_no_pos_wordnet` remains slightly better than the full method on this substitute benchmark, so the ablation secondary claim remains unreproduced.
- The final self-reported milestone is `core_claim_plus`: the core WSD benefit is reproduced on two public settings, but `secondary_claims` is not claimed because the POS-separation ablation did not reproduce the paper's reported direction on the WordNet substitute.

## Remaining

- Higher milestones would require SemCor/Raganato data if public access is prepared, additional paper baselines/backbones, multilingual experiments, or ablations that reproduce the paper's secondary-claim direction over neighborhood size and separability.

## Issues

- BabelNet 5.0 is gated/licensed and cannot be redistributed in this gym.
- The paper does not appear to have an official code release in the searched public results.
- Public web search was rechecked at wrap-up; no official SANDWiCH repository was found.
- The previous `action.yaml` requested a job, but this continuation has no logs or scores available, so the run either did not execute or did not leave artifacts.
- Job `2fc085a0-ce6` failed in `baseline/mfs.py` because generated adjective records could have empty candidates. Root cause: WordNet adjective satellites use POS `s`, while the generator filtered only exact `a`.
- Fixed the generator to bucket adjective satellites with adjectives and added a defensive baseline fallback for malformed records.
- Job `9b420931-c9c` reached baseline evaluation and produced an MFS `f1_all` of 12.5 on the generated split, confirming the task is non-trivial. It then failed when method training tried to call WordNet without the local NLTK data path.
- Fixed `method/sandwich.py` and `scripts/method.sh` so the method uses `data/downloads/nltk_data` consistently.
- Job `74e84464-9b4` completed method training and inference, then failed in `validate.py --compare` because `eval/evaluate.py` emitted an undeclared `accuracy` metric. Removed that duplicate metric so `scores.json` mirrors `reference.json`.
- Job `26274893-483` validated the fixed scoring schema successfully. The absolute scheduler log path was not mounted in this shell, but the system reported exit code 0 and the validated `scores.json` is present in the workspace.
- Post-reproducer validation initially failed because `scores.json` compared the substitute-benchmark MFS diagnostic against the paper's real-benchmark MFS number. Moved that diagnostic to `scoring/baseline_scores.json`; `python validate.py --post-reproducer` now passes.
- Reproduction integrity audit found likely leakage from WordNet examples in candidate glosses. Fixed `data.sandwich_data.gloss()` so definitions and lemmas remain but examples are excluded by default.
- Local login-node smoke tests are unreliable after package installation exposed corrupted/null-byte files in the system Python environment. The next validation will run inside the scheduler-managed container overlay.
- Updated the scorer's reproduced parameter count to 110M for the DeBERTa-v3-xsmall retrieval plus two DeBERTa-v3-small class encoders used by the current scripts.
- Job `2a74d342-b8b` used a short one-epoch configuration and produced only 35.5 F1. The next job increases training to five epochs and six neighborhood nodes per class while preserving the paper's pipeline.
- Job `c3b4faed-4c0` regenerated `scores.json` with the corrected class-scoring formula, but the 36.389 F1 result remains too far below the paper's 89.0 F1 for `validate.py --post-reproducer`.
- The new paired split uses all but one available WordNet example per selected sense for supervised training and reserves one different example per sense for evaluation, reducing the artificial train/eval sense mismatch of the earlier random split without leaking evaluation sentences into candidate definitions.
- Job `90157168-231` showed that the paired split alone is not sufficient: MFS reached 50.0 F1 and SANDWiCH reached only 30.918 F1. The next run fixes the training-pair imbalance by retaining all positives and sampling a bounded number of negatives per positive.
- Job `bd83e144-8af` retained balanced positives/negatives (`coarse` 2654/2654, `nv` 4159/4159, `nonverb` 4657/4657) but still predicted the first WordNet candidate for all 1394 evaluation rows. The next run enriches candidate and neighborhood-node text with training-only examples while keeping held-out evaluation sentences excluded.
- Job `82b98b9d-1f1` also predicted the first WordNet candidate for all 1394 evaluation rows. Since the same SANDWiCH pipeline previously learned with BERT-family weights, the next run uses `bert-base-uncased` to isolate a DeBERTa-v3 training/tokenization failure from the method itself.
- Job `ec8f6f1b-aa7` fixed the collapse: only 443 of 1394 predictions matched the first candidate, and SANDWiCH produced 1037 correct predictions versus 697 for MFS.
- Job `36853bca-e24` completed the added random split without runtime errors and produced a second positive result, raising the milestone to `core_claim_plus`.
- Job `c107c453-9be` completed all method and baseline runs but exited with code 1 because the ablation scorer emitted POS-specific F1 metrics that were not declared in `reference.json`. Added those metrics to the ablation experiment schema and reran validation.
- The POS-separation ablation result is negative on this public substitute: removing POS-separated class encoders was slightly better than the full configuration. This result is retained in `scores.json` and prevents claiming `secondary_claims`.

## Deviations from Paper

- Paper used BabelNet 5.0; this reproduction uses WordNet because BabelNet dumps and derived graph products are license-gated. The SANDWiCH graph-neighborhood procedure is preserved.
- Paper used SemCor plus Raganato et al. data; this first job uses WordNet example sentences to create a public, redistributable scaled benchmark.
- Several runs used DeBERTa-v3-xsmall for coarse retrieval and DeBERTa-v3-small for POS-separated class encoders, matching the paper's backbone roles at scaled public-benchmark size, but that configuration collapsed to first-candidate predictions in this container. The successful core run uses `bert-base-uncased`, a backbone family represented in the paper's model comparison.
