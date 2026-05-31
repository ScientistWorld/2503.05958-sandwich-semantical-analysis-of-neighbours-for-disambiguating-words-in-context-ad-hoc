# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 10:05] - none
- Read the paper and extracted the core SANDWiCH components.
- Implemented the benchmark scaffold and prepared the first end-to-end job.

### [2026-05-31 10:15] - none
- Audited the continuation workspace.
- Found a plausible reduced SANDWiCH implementation, but no completed run or `scores.json`.
- Resubmitting the smoke job before claiming `method_runs`.

### [2026-05-31 10:25] - none
- Reviewed failed job `2fc085a0-ce6`.
- Fixed WordNet adjective satellite candidate generation and resubmitted the smoke job.

### [2026-05-31 10:32] - none
- Reviewed failed job `9b420931-c9c`.
- Baseline evaluation ran; method training failed on missing NLTK path.
- Patched method runtime to load the local downloaded NLTK data before scoring glosses.

### [2026-05-31 10:50] - core_claim
- Reviewed job `74e84464-9b4`: baseline and SANDWiCH predictions were produced for 200 WordNet-example WSD instances.
- Fixed the evaluator schema after the job failed only because it wrote an undeclared duplicate `accuracy` metric.
- Regenerated `scoring/scores.json` and validated it with `python validate.py --compare`.
- Reproduced the core claim on the public WordNet substitute: SANDWiCH scored 92.5 `f1_all` versus 12.5 for MFS, with 100.0 coverage.

### [2026-05-31 11:00] - core_claim
- CPU validation job `26274893-483` exited 0 after rerunning evaluation and `validate.py --compare`.
- Restored `scripts/run.sh` to a complete smoke reproduction job and added validation to `scripts/reproduce.sh`.

### [2026-05-31 11:08] - core_claim
- Fixed post-reproducer validation by keeping `scores.json` paper-comparable and moving the WordNet-substitute MFS diagnostic to `scoring/baseline_scores.json`.
- `python validate.py --post-reproducer` passes.

## Stop Justification
- Completed at milestone `core_claim`.
