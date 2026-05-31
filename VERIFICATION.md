# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`, with working SANDWiCH reproduction artifacts for the paired WordNet-example split, a random split, and a reduced-system ablation. The claimed milestone is justified: the paper's computational approach runs end-to-end, improves over the diagnostic MFS baseline on two public WordNet WSD settings, and preserves full coverage. The secondary ablation direction is documented as not reproduced, so the workspace correctly stops below `secondary_claims`.

## Issues Found

- Minor: method-agnostic documentation leaked implementation details in `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md`.
- Minor: the ablation experiment key exposed a specific implementation detail, which made the from-scratch-facing scoring docs less neutral.
- Minor: `scripts/evaluate.sh` only rebuilt the primary experiment score, even though `scores.json` and `TARGETS.md` cover three experiments.

## Fixes Applied

- Reworded the problem, evaluation, experiment, target, and direction documents so from-scratch scientists see the WSD task, metrics, constraints, and allowed research space without implementation details.
- Renamed the ablation scoring group to `wordnet_component_ablation` across `reference.json`, all score files, evaluation scripts, train/test evaluators, and progress notes.
- Updated `scripts/evaluate.sh` to evaluate all available prediction artifacts and merge them into `scoring/scores.json`.
- Re-ran `bash scripts/evaluate.sh`, `python validate.py --compare`, and `python validate.py --post-reproducer`; all checks passed.
- Verified download URLs for NLTK WordNet/OMW and the HuggingFace model configs with `curl -I -L`; all resolved to 2xx after redirects.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can compare against the reproduced artifacts and train/test slices, and from-scratch agents can use the problem, data, and evaluation contract without needing the paper method. The key limitation is that the gym uses a public WordNet-derived substitute instead of the paper's gated BabelNet/SemCor/Raganato setup.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: public WordNet substitute rather than the original gated benchmark resources
