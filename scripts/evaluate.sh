#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

tmp_dir="tmp/evaluate_scores"
rm -rf "$tmp_dir"
mkdir -p "$tmp_dir"

parts=()

if [ -s outputs/sandwich_predictions.jsonl ]; then
  python -m eval.evaluate \
    --sandwich outputs/sandwich_predictions.jsonl \
    --mfs outputs/mfs_predictions.jsonl \
    --metadata outputs/method_metadata.json \
    --experiment-name wordnet_examples_wsd \
    --method-name sandwich_wordnet \
    --out "$tmp_dir/wordnet_examples_wsd.json"
  parts+=("$tmp_dir/wordnet_examples_wsd.json")

  python -m eval.evaluate \
    --sandwich outputs/sandwich_predictions.jsonl \
    --mfs outputs/mfs_predictions.jsonl \
    --metadata outputs/method_metadata.json \
    --experiment-name wordnet_component_ablation \
    --method-name sandwich_wordnet \
    --out "$tmp_dir/wordnet_component_ablation_full.json"
  parts+=("$tmp_dir/wordnet_component_ablation_full.json")
fi

if [ -s outputs/random/sandwich_predictions.jsonl ]; then
  python -m eval.evaluate \
    --sandwich outputs/random/sandwich_predictions.jsonl \
    --mfs outputs/random/mfs_predictions.jsonl \
    --metadata outputs/random/method_metadata.json \
    --experiment-name wordnet_random_split_wsd \
    --method-name sandwich_wordnet \
    --out "$tmp_dir/wordnet_random_split_wsd.json"
  parts+=("$tmp_dir/wordnet_random_split_wsd.json")
fi

if [ -s outputs/ablation_no_pos/sandwich_predictions.jsonl ]; then
  python -m eval.evaluate \
    --sandwich outputs/ablation_no_pos/sandwich_predictions.jsonl \
    --mfs outputs/mfs_predictions.jsonl \
    --metadata outputs/ablation_no_pos/method_metadata.json \
    --experiment-name wordnet_component_ablation \
    --method-name sandwich_no_pos_wordnet \
    --out "$tmp_dir/wordnet_component_ablation_reduced.json"
  parts+=("$tmp_dir/wordnet_component_ablation_reduced.json")
fi

if [ "${#parts[@]}" -eq 0 ]; then
  echo "No prediction artifacts found under outputs/." >&2
  exit 1
fi

python -m eval.merge_scores --out scoring/scores.json "${parts[@]}"
