# Constraints

Future methods must use the provided train/eval split and candidate inventory under `data/` unless they explicitly document a new experiment name.

The prediction interface must remain method-agnostic JSON Lines consumed by `scripts/evaluate.sh`.

Do not improve scores by using the eval labels during training, changing the candidate inventory, dropping hard instances, or reporting fewer predictions. If a larger model is used, report its `param_count_M` so the constraint metric captures the resource change.

For ablation experiments, keep the same train/eval split, candidate inventory, and prediction format as the corresponding full-system run. Only the reduced capability under test should change.
