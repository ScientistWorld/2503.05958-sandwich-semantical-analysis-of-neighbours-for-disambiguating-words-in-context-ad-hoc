> **Historical (superseded).** This file describes an earlier version of the gym (WordNet-example substitute data, coverage and parameter-count metrics). The current gym is described in `briefing/`, `scoring/` and `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`, with working reproduction artifacts for the paired WordNet-example split, a random split, and a reduced-system ablation. The claimed milestone remains justified: the paper's computational approach runs end-to-end, improves over the diagnostic MFS baseline on two public WordNet WSD settings, and preserves full coverage. The secondary ablation direction is documented as not reproduced, so the workspace correctly stops below `secondary_claims`.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md`, `scoring/CONSTRAINTS.md`, `scoring/TARGETS.md`, and `briefing/evaluation.md` had wording tied more closely than necessary to the current implementation or current reproduced run.
- Minor: tracked `jobs/` and `trajectory/` execution traces were present even though they are not reusable gym deliverables.
- Minor/infrastructure: `README.md`, `manifest.json`, and `protocol.md` are currently bind-mounted to `devtmpfs[/null]` in this runtime and cannot be removed or restored from inside the container. `README.md` and `manifest.json` are regular tracked files in git HEAD, and `protocol.md` is ignored, so a fresh clone is not affected.

## Fixes Applied

- Reworded the method-agnostic and high-level scoring documents so from-scratch scientists see the WSD task, metrics, constraints, and allowed research space without current-method wording.
- Removed tracked execution traces from `jobs/` and `trajectory/`; the directories remain ignored for future generated logs.
- Verified download URLs for NLTK WordNet/OMW and the HuggingFace model configs with `curl -I -L`; all resolved to 2xx after redirects.
- Re-ran `bash scripts/evaluate.sh`, `python validate.py --compare`, and `python validate.py --post-reproducer`; all checks passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can compare against the reproduced artifacts and train/test slices, and from-scratch agents can use the problem, data, and evaluation contract without needing the paper method. The key limitation is that the gym uses a public WordNet-derived substitute instead of the paper's gated BabelNet/SemCor/Raganato setup.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: public WordNet substitute rather than the original gated benchmark resources
