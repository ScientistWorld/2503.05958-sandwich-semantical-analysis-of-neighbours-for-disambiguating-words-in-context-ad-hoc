# Progress

## What Works

- Paper analyzed. Core method is SANDWiCH: coarse candidate retrieval, separable semantic neighborhoods, POS-separated cross-encoders, and confidence-weighted class scoring.
- Implemented data generation, baseline prediction, method training/inference, and method-agnostic evaluation scripts.
- Downloaded NLTK WordNet/OMW data and linked the cached `bert-base-uncased` model into `data/downloads/`.
- Job `74e84464-9b4` completed the baseline and SANDWiCH prediction pipeline on the 200-instance WordNet-example benchmark. The job exited nonzero only because validation rejected an undeclared duplicate metric, which has been fixed.
- `python validate.py --compare` now passes locally on regenerated scores.
- CPU validation job `26274893-483` exited 0 after rerunning `scripts/evaluate.sh` and `python validate.py --compare` in the scheduler environment.
- Verifier attempt 1 rejected the diagnostic MFS score in `scores.json` because the WordNet-substitute MFS value is not paper-comparable to the SemCor/Raganato MFS reference. The main `scores.json` now reports only the paper-comparable proposed-method score; the substitute MFS diagnostic is retained in `scoring/baseline_scores.json`.

## Results

- Current milestone: `core_claim`.
- Reproduced WordNet substitute experiment:
  - `sandwich_wordnet`: `f1_all` 92.5, `f1_nouns` 93.878, `f1_verbs` 95.918, `coverage` 100.0, `param_count_M` 330.0.
- Diagnostic WordNet-substitute baseline retained outside the paper-comparison contract:
  - `mfs_wordnet`: `f1_all` 12.5, `f1_nouns` 10.204, `f1_verbs` 8.163, `coverage` 100.0.
- Paper reference for Table 1 core comparison: MFS 65.5 `f1_all`; SANDWiCH 89.0 `f1_all`.
- The reproduced numbers are not expected to match exactly because this gym uses a public WordNet-example substitute rather than SemCor/Raganato+BabelNet, but the method beats the non-trivial MFS baseline by 80.0 absolute `f1_all` points while preserving 100.0 coverage.

## Remaining

- Core-claim reproduction is complete and packaged.
- Higher milestones would require adding more settings: larger WordNet split, SemCor/Raganato data if public access is prepared, or more paper baselines/backbones.

## Issues

- BabelNet 5.0 is gated/licensed and cannot be redistributed in this gym.
- The paper does not appear to have an official code release in the searched public results.
- The previous `action.yaml` requested a job, but this continuation has no logs or scores available, so the run either did not execute or did not leave artifacts.
- Job `2fc085a0-ce6` failed in `baseline/mfs.py` because generated adjective records could have empty candidates. Root cause: WordNet adjective satellites use POS `s`, while the generator filtered only exact `a`.
- Fixed the generator to bucket adjective satellites with adjectives and added a defensive baseline fallback for malformed records.
- Job `9b420931-c9c` reached baseline evaluation and produced an MFS `f1_all` of 12.5 on the generated split, confirming the task is non-trivial. It then failed when method training tried to call WordNet without the local NLTK data path.
- Fixed `method/sandwich.py` and `scripts/method.sh` so the method uses `data/downloads/nltk_data` consistently.
- Job `74e84464-9b4` completed method training and inference, then failed in `validate.py --compare` because `eval/evaluate.py` emitted an undeclared `accuracy` metric. Removed that duplicate metric so `scores.json` mirrors `reference.json`.
- Job `26274893-483` validated the fixed scoring schema successfully. The absolute scheduler log path was not mounted in this shell, but the system reported exit code 0 and the validated `scores.json` is present in the workspace.
- Post-reproducer validation initially failed because `scores.json` compared the substitute-benchmark MFS diagnostic against the paper's real-benchmark MFS number. Moved that diagnostic to `scoring/baseline_scores.json`; `python validate.py --post-reproducer` now passes.

## Deviations from Paper

- Paper used BabelNet 5.0; this reproduction uses WordNet because BabelNet dumps and derived graph products are license-gated. The SANDWiCH graph-neighborhood procedure is preserved.
- Paper used SemCor plus Raganato et al. data; this first job uses WordNet example sentences to create a public, redistributable scaled benchmark.
- Paper's main backbone is DeBERTa-v3-small; this first run uses cached `bert-base-uncased`, a backbone family included in the paper's backbone comparison, to avoid a new model download before the first smoke run.
