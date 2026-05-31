# Progress

## What Works

- Paper analyzed. Core method is SANDWiCH: coarse candidate retrieval, separable semantic neighborhoods, POS-separated cross-encoders, and confidence-weighted class scoring.
- Implemented data generation, baseline prediction, method training/inference, and method-agnostic evaluation scripts.
- Downloaded NLTK WordNet/OMW data and linked the cached `bert-base-uncased` model into `data/downloads/`.

## Results

- No reproduced scores yet. A GPU job is being submitted to train and evaluate the implemented method.
- Continuation audit on 2026-05-31 found no `scoring/scores.json`, so no milestone above `none` is justified yet. The next submitted job must produce real baseline and SANDWiCH predictions.

## Remaining

- Run the first end-to-end job.
- Inspect `scoring/scores.json`; if SANDWiCH does not beat the MFS baseline, debug data balance, training scale, or hyperparameters and resubmit.

## Issues

- BabelNet 5.0 is gated/licensed and cannot be redistributed in this gym.
- The paper does not appear to have an official code release in the searched public results.
- The previous `action.yaml` requested a job, but this continuation has no logs or scores available, so the run either did not execute or did not leave artifacts.
- Job `2fc085a0-ce6` failed in `baseline/mfs.py` because generated adjective records could have empty candidates. Root cause: WordNet adjective satellites use POS `s`, while the generator filtered only exact `a`.
- Fixed the generator to bucket adjective satellites with adjectives and added a defensive baseline fallback for malformed records.
- Job `9b420931-c9c` reached baseline evaluation and produced an MFS `f1_all` of 12.5 on the generated split, confirming the task is non-trivial. It then failed when method training tried to call WordNet without the local NLTK data path.
- Fixed `method/sandwich.py` and `scripts/method.sh` so the method uses `data/downloads/nltk_data` consistently.

## Deviations from Paper

- Paper used BabelNet 5.0; this reproduction uses WordNet because BabelNet dumps and derived graph products are license-gated. The SANDWiCH graph-neighborhood procedure is preserved.
- Paper used SemCor plus Raganato et al. data; this first job uses WordNet example sentences to create a public, redistributable scaled benchmark.
- Paper's main backbone is DeBERTa-v3-small; this first run uses cached `bert-base-uncased`, a backbone family included in the paper's backbone comparison, to avoid a new model download before the first smoke run.
